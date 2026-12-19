"""Read only development targets and the fixed, per-passage embedding cache."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from classify import ticker
from corpus import CACHE, KNOWN_CASES, ROOT, corpus, rows, split_companies
from market.assisted_labels import MASTER, verify_release
from retrieve import ANCHORS, BUSINESS, WEIGHTS, grouped

META = ["代码", "数据集", "A广义来源", "广义阶段"]


@dataclass(frozen=True)
class Report:
    passages: tuple[str, ...]
    pages: tuple[int, ...]
    semantic: np.ndarray
    business: np.ndarray


def select(labels, original, known):
    """Only index and target leave this function. No label-derived inputs."""
    if labels["代码"].duplicated().any() or set(labels["代码"]) != set(original):
        raise ValueError("代码重复或与原公司清单不一致")
    if not labels["数据集"].equals(labels["代码"].map(original)):
        raise ValueError("冻结划分与原公司划分不一致")
    if not labels["A广义来源"].isin(["AI辅助", "初次抽查", "补充复核"]).all():
        raise ValueError("未知抽查来源")
    reasons, targets = Counter(), {}
    for code, split, source, stage in labels[META].itertuples(index=False, name=None):
        if split != "开发":
            reasons[split] += 1
        elif code in known or source != "AI辅助":
            reasons["已知或个人抽查"] += 1
        elif stage == "U":
            reasons["参考待定"] += 1
        elif stage in ("0", "1", "2", "3"):
            targets[code] = int(stage)
        else:
            raise ValueError("目标阶段缺失或无效")
    return dict(sorted(targets.items())), dict(reasons)


def read_targets(folder: Path, seal: str):
    verify_release(folder, seal)
    labels = pd.read_csv(
        folder / MASTER, usecols=META, dtype=str, keep_default_na=False
    )
    original = split_companies(rows(ROOT / "pool.csv"))
    return select(
        labels,
        {ticker(k): v for k, v in original.items()},
        {ticker(k) for k in KNOWN_CASES},
    )


def check_duplicates(reports):
    # Reject shared full reports and near duplicates with matching substantive passages.
    postings = defaultdict(list)
    sizes = []
    fingerprints = set()
    for i, report in enumerate(reports):
        fingerprint = hashlib.sha256("".join(report.passages).encode()).digest()
        if not report.passages or fingerprint in fingerprints:
            raise ValueError("空报告或全文重复，需按重复组重新划分")
        fingerprints.add(fingerprint)
        content = {p for p in report.passages if len(p) >= 40}
        overlaps = Counter(j for p in content for j in postings[p])
        for j, common in overlaps.items():
            if common >= 5 and common / (len(content) + sizes[j] - common) >= 0.8:
                raise ValueError("报告内容高度重合，需按重复组重新划分")
        sizes.append(len(content))
        for p in content:
            postings[p].append(i)


def load_reports(snapshot: Path, codes):
    # Recompute the source digest from the report chapters, not from annotation evidence.
    docs = corpus(snapshot)
    payload = (
        json.dumps(docs, ensure_ascii=False) + BUSINESS + str(ANCHORS) + str(WEIGHTS)
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    with np.load(CACHE / "semantic.npz", allow_pickle=False) as archive:
        if str(archive["digest"]) != digest:
            raise ValueError("章节或固定锚点与 BGE 缓存不一致，请先重跑 retrieve.py")
        raw = archive["raw"]
    if (
        raw.shape != (len(docs), 1 + sum(map(len, ANCHORS.values())))
        or not np.isfinite(raw).all()
    ):
        raise ValueError("逐段语义缓存损坏")
    keys = set(codes)
    index = defaultdict(list)
    for pos, doc in enumerate(docs):
        code = ticker(doc["code"])
        if code in keys:
            if doc["split"] != "开发":
                raise ValueError("检测到开发集以外的公司")
            index[code].append(pos)
    if set(index) != keys:
        raise ValueError("缺少报告")
    reports = []
    for code in codes:
        pos = index[code]
        part = raw[pos]
        reports.append(
            Report(
                tuple(docs[i]["text"] for i in pos),
                tuple(docs[i]["page"] for i in pos),
                grouped(part[:, 1:]),
                part[:, 0],
            )
        )
    check_duplicates(reports)
    return reports, digest
