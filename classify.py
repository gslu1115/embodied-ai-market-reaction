"""Summarize independently scored passages; keep the evidence separate from B's inputs."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from corpus import CACHE, RESULTS, save
from retrieve import ANCHORS, BUSINESS, WEIGHTS
from stages import contextual, keyword, similarity

METHODS = ("关键词", "TF-IDF", "BGE", "BGE+语境")
TOP = 3


def ticker(code):
    suffix = ".SH" if code.startswith("6") else ".SZ"
    return code + suffix


def summarize(docs, scores):
    indexes = defaultdict(list)
    for i, doc in enumerate(docs):
        indexes[doc["code"]].append(i)
    bge, tfidf, business = scores["bge"], scores["tfidf"], scores["business"]
    semantic, top, decisions, trace = [], [], [], []
    for code, ix in indexes.items():
        tick = ticker(code)
        best = sorted(ix, key=lambda i: (-business[i], docs[i]["id"]))[:TOP]
        base = {"代码": tick, "简称": docs[ix[0]]["name"]}
        strength = np.mean(business[best], dtype=np.float64)
        semantic.append(
            {
                **base,
                "数据集": docs[ix[0]]["split"],
                "有效段数": len(ix),
                "BGE语义强度": f"{strength:.6f}",
                "TFIDF主题最高分": f"{tfidf[ix, 0].max():.6f}",
            }
        )
        for rank, i in enumerate(best, 1):
            d = docs[i]
            top.append(
                {
                    **base,
                    "排名": rank,
                    "段落编号": d["id"],
                    "证据页序": d["page"],
                    "业务锚点相似度": repr(float(business[i])),
                    "原文链接": d["url"],
                }
            )

        def vector_result(mat, cut):
            # Pick one piece of evidence by relevance, then compare the four stage anchors.
            idx = max(ix, key=lambda k: mat[k, 0])
            return similarity(mat[idx], cut)

        keys = [keyword(docs[i]["text"]) for i in ix]
        candidates = []
        for i in ix:
            text = docs[i]["text"]
            level, reason = contextual(text, bge[i])
            candidates.append((level, float(bge[i, level + 1]), float(business[i]), i, reason))
        level, _, _, i, why = max(candidates)
        if level == 0:
            i = best[0]
        proof = docs[i]
        decisions.append(
            {
                **base,
                "数据集": proof["split"],
                "关键词": max(keys),
                "TF-IDF": vector_result(tfidf, 0.09),
                "BGE": vector_result(bge, 0.64),
                "BGE+语境": level,
            }
        )
        trace.append(
            {
                **base,
                "模型预测阶段": level,
                "段落编号": proof["id"],
                "证据页序": proof["page"],
                "模型依据片段": proof["text"],
                "提示": why if level else "未检出充分企业证据，附最相关段供复查",
                "原文链接": proof["url"],
            }
        )
    return semantic, top, decisions, trace


def load_scores():
    """Validate the cached passage index before classification or cross-reproduction."""
    payload = (CACHE / "passages.json").read_text(encoding="utf8")
    docs = json.loads(payload)
    digest = hashlib.sha256((payload + BUSINESS + str(ANCHORS) + str(WEIGHTS)).encode()).hexdigest()
    with np.load(CACHE / "full_scores.npz") as archive:
        if str(archive["digest"]) != digest or int(archive["total"]) != len(docs):
            raise ValueError("Re-run retrieve.py for this version")
        data = {key: archive[key] for key in ("bge", "tfidf", "business")}
    return docs, data


def run():
    docs, data = load_scores()
    sem, top, decisions, trace = summarize(docs, data)
    save(RESULTS / "语义强度.csv", sem)
    save(RESULTS / "BGE入选段落.csv", top)
    save(CACHE / "模型结果.csv", decisions)
    save(CACHE / "模型证据.csv", trace)
    ids = {d["段落编号"] for d in top}
    save(
        CACHE / "入选段落原文.csv",
        [
            {
                "代码": ticker(d["code"]),
                "段落编号": d["id"],
                "页序": d["page"],
                "原文链接": d["url"],
                "清理后段落": d["text"],
            }
            for d in docs
            if d["id"] in ids
        ],
    )
    print("Companies / passages / selected:", len(sem), len(docs), len(top))


if __name__ == "__main__":
    run()
