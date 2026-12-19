"""Verify A's public features against a local retrieval run; export aggregates only."""

from pathlib import Path

import numpy as np
import pandas as pd

from classify import load_scores, summarize
from corpus import RESULTS, rows
from evaluate import export_comparison, test_set
from market.assisted_labels import STATUS, VERSION, read_assisted, verify_release
from market.contract import BROAD, SEMANTIC, aligned_features, keyed, read_features
from market.snapshot import save_json


def assisted_reference(predictions, features: pd.DataFrame) -> tuple[list, dict]:
    """Diagnostic only. Never change reference status or use a predicted stage as a label."""
    predicted = pd.DataFrame(predictions).set_index("代码", verify_integrity=True).sort_index()
    if (
        not features["标注状态"].eq(STATUS).all()
        or not features[BROAD].isin(["0", "1", "2", "3", "U"]).all()
        or not predicted["数据集"].equals(features["数据集"])
    ):
        raise ValueError("辅助阶段、状态或公司划分不一致")
    stages = features.loc[features["数据集"].eq("测试"), BROAD]
    known = stages[stages.ne("U")]
    if known.empty:
        raise ValueError("没有可供对照的明确辅助测试阶段")
    selected = [(int(value), predicted.loc[code].to_dict()) for code, value in known.items()]
    return selected, {
        "版本": VERSION,
        "双人独立人工冻结": False,
        "测试公司": len(stages),
        "参考阶段U": len(stages) - len(known),
        "辅助对照公司": len(known),
    }


def compare_text(
    workspace: Path,
    delivery: Path,
    labels: Path | None,
    *,
    assisted_labels: Path | None = None,
    seal: str | None = None,
) -> dict:
    if labels is not None and assisted_labels is not None:
        raise ValueError("人工与辅助对照必须分开运行")
    if (assisted_labels is None) != (seal is None):
        raise ValueError("请同时提供 --assisted-labels 和 --seal")
    if assisted_labels is not None:
        verify_release(assisted_labels, seal)
    docs, scores = load_scores()
    summary, top, predictions, _ = summarize(docs, scores)
    reference = keyed(RESULTS / "语义强度.csv")
    features = read_features(delivery, reference.index, frozen=False)
    rebuilt = pd.DataFrame(summary).set_index("代码", verify_integrity=True).sort_index()
    if not reference.index.equals(rebuilt.index):
        raise ValueError("文本复现公司不一致")
    if not (
        rebuilt["数据集"].equals(features["数据集"])
        and rebuilt["有效段数"].equals(reference["有效段数"].astype(int))
    ):
        raise ValueError("复现分段或公司划分不符")
    errors = {
        "BGE": np.abs(features[SEMANTIC] - rebuilt[SEMANTIC].astype(float)),
        "TF-IDF": np.abs(
            reference["TFIDF主题最高分"].astype(float) - rebuilt["TFIDF主题最高分"].astype(float)
        ),
    }
    keys = ["代码", "排名", "段落编号", "证据页序"]
    published = pd.DataFrame(rows(delivery / "BGE入选段落.csv"))
    left = pd.DataFrame(top).astype(str).set_index(keys, verify_integrity=True).sort_index()
    right = published.set_index(keys, verify_integrity=True).sort_index()
    changed = len(left.index.symmetric_difference(right.index))
    if not changed:
        score_delta = (
            left["业务锚点相似度"].astype(float) - right["业务锚点相似度"].astype(float)
        ).abs()
        if not np.isfinite(score_delta).all() or score_delta.max() > 1.01e-6:
            raise ValueError("入选段落的原始分数复算差异超过容差")
    stats = {
        "公司数": len(summary),
        "有效段落": len(docs),
        "入选段落": len(top),
        "入选键对称差": changed,
    }
    if not changed:
        stats["入选段落最大绝对误差"] = float(score_delta.max())
    for method, error in errors.items():
        stats[method + "显示值不同"] = int(error.ne(0).sum())
        stats[method + "最大绝对误差"] = float(error.max())
    # Different ONNX CPU kernels can change the last displayed decimal.
    if changed or any(s.isna().any() or s.max() > 1.01e-6 for s in errors.values()):
        raise ValueError(f"文本复现差异超过容差，请核对数据和模型版本。{stats}")
    out = workspace / ("text_check_assisted" if assisted_labels is not None else "text_check")
    out.mkdir(parents=True, exist_ok=True)
    if labels is not None:
        aligned_features(labels, features, workspace / "snapshot")
        test = test_set(predictions, rows(labels / "阶段标签.csv"), provisional=False)
        export_comparison(test, out, "已冻结人工标签")
        stats["人工测试公司"] = len(test)
    elif assisted_labels is not None:
        frozen = read_assisted(assisted_labels, seal, delivery, workspace / "snapshot", features)
        test, counts = assisted_reference(predictions, frozen)
        title = f"{VERSION} AI 辅助对照，未经双人独立人工确认"
        export_comparison(test, out, title, source=title)
        stats.update(counts)
        stats["清单SHA256"] = seal.lower()
    save_json(out / "交叉复现.json", stats)
    print("文本交叉核对", stats)
    return stats
