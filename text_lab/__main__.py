"""Run a private, paired, out-of-fold classification audit without touching market labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from corpus import ROOT
from market.assisted_labels import verify_release
from text_lab.data import load_reports, read_targets
from text_lab.evidence import evidence, fixed_predictions
from text_lab.models import (
    KINDS,
    N_OUTER,
    SEED,
    fit_fold,
    metrics,
    splits,
    tfidf_baseline,
)

BASE = ("关键词", "TF-IDF", "BGE", "BGE+语境")
SELECTED = "内层选模"
METHODS = (*BASE, *KINDS, SELECTED)
OUTPUT = ROOT / "private/text_v05"


def paired(y, pred, draws=3000):
    """Resample companies jointly within each reference stage, holding OOF fits fixed."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == k) for k in range(4)]
    idx = np.hstack([rng.choice(g, (draws, len(g))) for g in groups])
    values = {}
    for name in (SELECTED, "关键词", "BGE+语境"):

        def scores(ix):
            m = metrics(y[ix], pred[name][ix])
            return m["宏F1"], m["阶段3召回率"]

        values[name] = np.asarray([scores(i) for i in idx])
    result = []
    for base in ("关键词", "BGE+语境"):
        delta = values[SELECTED] - values[base]
        for j, label in enumerate(("宏F1", "阶段3召回率")):
            lo, hi = np.quantile(delta[:, j], [0.025, 0.975])
            point = metrics(y, pred[SELECTED])[label] - metrics(y, pred[base])[label]
            result.append(
                dict(
                    方法=SELECTED,
                    对照=base,
                    指标=label,
                    差值=point,
                    下限=lo,
                    上限=hi,
                    重采样次数=draws,
                )
            )
    return result


def run_folds(reports, y):
    x = pd.DataFrame(evidence(r) for r in reports).to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("特征有缺失")
    pred = {k: np.full(len(y), -1, dtype=int) for k in METHODS}
    for i, report in enumerate(reports):
        for method, level in fixed_predictions(report).items():
            pred[method][i] = level
    assignment = np.zeros(len(y), int)
    settings = []
    for fold, (train, test) in enumerate(splits(y, N_OUTER, SEED), 1):
        if np.intersect1d(train, test).size or assignment[test].any():
            raise ValueError("重复或交叉的外层公司")
        print(f"外层 {fold}/{N_OUTER}，训练 {len(train)}，验证 {len(test)}", flush=True)
        chosen, log = fit_fold(x[train], y[train], x[test], SEED + fold * 100)
        for name, labels in chosen.items():
            pred[name][test] = labels
        pred["TF-IDF"][test] = tfidf_baseline(
            [reports[i] for i in train], [reports[i] for i in test]
        )
        assignment[test] = fold
        settings.append(dict(外折=fold, 训练数=len(train), 验证数=len(test), **log))
    if not assignment.all() or not all(
        np.isin(p, range(4)).all() for p in pred.values()
    ):
        raise ValueError("外层折外预测不完整")
    return pred, assignment, settings


def write_results(folder, codes, y, pred, assignment, settings, metadata):
    summary, per_fold, confusion = [], [], []
    for method in METHODS:
        p = pred[method]
        summary.append(dict(方法=method, 公司数=len(y), **metrics(y, p)))
        for fold in range(1, N_OUTER + 1):
            mask = assignment == fold
            per_fold.append(
                dict(
                    方法=method,
                    外折=fold,
                    公司数=int(mask.sum()),
                    **metrics(y[mask], p[mask]),
                )
            )
        for label in range(4):
            row = np.bincount(p[y == label], minlength=4)
            confusion.append(
                dict(
                    方法=method,
                    参考阶段=label,
                    **{f"预测{i}": n for i, n in enumerate(row)},
                )
            )
    results = {
        "方法对照": summary,
        "逐折指标": per_fold,
        "混淆矩阵": confusion,
        "内层选择": settings,
        "配对差值": paired(y, pred),
        "公司折外预测": dict(代码=codes, 外折=assignment, 参考阶段=y, **pred),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in results.items():
        pd.DataFrame(data).to_csv(
            folder / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    (folder / "运行记录.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="v04-ai 广义阶段的嵌套交叉验证")
    parser.add_argument(
        "--labels", type=Path, default=ROOT / "private/ai_v04/冻结_v04_ai"
    )
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "private/market/v2/snapshot"
    )
    parser.add_argument("--seal", required=True, help="收件或冻结时单独保存的清单摘要")
    args = parser.parse_args()
    targets, excluded = read_targets(args.labels, args.seal)
    codes = list(targets)
    y = np.array(list(targets.values()))
    reports, digest = load_reports(args.snapshot, codes)
    metadata = dict(
        版本="v04-ai",
        参考="广义阶段，AI辅助冻结",
        随机种子=SEED,
        清单摘要=args.seal,
        语义缓存输入摘要=digest,
        排除=excluded,
        阶段分布=dict(Counter(targets.values())),
        公司数=len(y),
    )
    predictions, folds, settings = run_folds(reports, y)
    verify_release(args.labels, args.seal)
    write_results(OUTPUT, codes, y, predictions, folds, settings, metadata)


if __name__ == "__main__":
    main()
