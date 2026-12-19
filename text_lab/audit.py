"""Independently check saved folds, then run shuffled-target negative controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from corpus import ROOT
from market.assisted_labels import verify_release
from text_lab.data import load_reports, read_targets
from text_lab.evidence import evidence
from text_lab.models import N_OUTER, SEED, fit_fold, metrics, splits

DEST = ROOT / "private/text_v05"


def verify_scores(frame, summary):
    y = frame["参考阶段"].to_numpy()
    for _, row in summary.iterrows():
        p = frame[row["方法"]].to_numpy()
        actual = [
            accuracy_score(y, p),
            f1_score(y, p, average="macro"),
            recall_score(y == 3, p == 3),
            precision_score(y == 3, p == 3, zero_division=0),
        ]
        expected = [row[k] for k in ("准确率", "宏F1", "阶段3召回率", "阶段3精确率")]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def rerun(x, y):
    result = {}
    assignment = np.zeros(len(y), int)
    for fold, (tr, te) in enumerate(splits(y, N_OUTER, SEED), 1):
        predictions, _ = fit_fold(x[tr], y[tr], x[te], SEED + fold * 100)
        for name, values in predictions.items():
            result.setdefault(name, np.full(len(y), -1, dtype=int))[te] = values
        assignment[te] = fold
    return result, assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels", type=Path, default=ROOT / "private/ai_v04/冻结_v04_ai"
    )
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "private/market/v2/snapshot"
    )
    parser.add_argument("--seal", required=True)
    parser.add_argument("--shuffles", type=int, default=5)
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("打乱次数须为正")
    targets, _ = read_targets(args.labels, args.seal)
    frame = pd.read_csv(DEST / "公司折外预测.csv")
    if frame["代码"].tolist() != list(targets):
        raise ValueError("公司集合或顺序不符")
    y = np.array(list(targets.values()))
    np.testing.assert_array_equal(frame["参考阶段"], y)
    verify_scores(frame, pd.read_csv(DEST / "方法对照.csv"))
    reports, _ = load_reports(args.snapshot, list(targets))
    x = pd.DataFrame(evidence(r) for r in reports).to_numpy(float)
    predicted, assignment = rerun(x, y)
    np.testing.assert_array_equal(assignment, frame["外折"])
    for name, values in predicted.items():
        np.testing.assert_array_equal(values, frame[name])
    print("原始折外结果复核通过", flush=True)
    records = []
    for i in range(args.shuffles):
        seed = SEED + 1000 + i
        shuffled = np.random.default_rng(seed).permutation(y)
        values, _ = rerun(x, shuffled)
        for name in ("内层选模", "等权融合"):
            records.append(
                dict(打乱种子=seed, 方法=name, **metrics(shuffled, values[name]))
            )
        print(f"置换 {i + 1}/{args.shuffles}", flush=True)
    verify_release(args.labels, args.seal)
    data = pd.DataFrame(records)
    data.to_csv(DEST / "打乱标签检查.csv", index=False, encoding="utf-8-sig")
    print(data.groupby("方法")[["宏F1", "阶段3召回率"]].median())


if __name__ == "__main__":
    main()
