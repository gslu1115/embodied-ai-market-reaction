"""Offline, standard-library validation for the versioned blind handoff."""

import argparse
from collections import defaultdict
from statistics import mean

from corpus import ROOT, rows
from handoff import FIELDS, keyed


def check(folder):
    companies = keyed(rows(folder / "公司清单.csv"))
    features = keyed(rows(folder / "文本特征_联调.csv"), companies)
    scores = defaultdict(list)
    for entry in rows(folder / "BGE入选段落.csv"):
        scores[entry["代码"]].append(entry)
    if set(scores) != set(companies):
        raise ValueError("Incomplete Top-3 coverage")
    for tick, r in features.items():
        if list(r) != FIELDS or any(r[k] for k in ["分组", "业务阶段", "模型预测阶段", "严格交付"]):
            raise ValueError("Unexpected columns or stage information: " + tick)
        expected = (
            10000 * (int(r["人形机器人次数"]) + int(r["具身智能次数"])) / int(r["报告字符数"])
        )
        if abs(expected - float(r["关键词频率"])) > 5.01e-7:
            raise ValueError("Frequency error: " + tick)
        selected = scores[tick]
        if len(selected) != min(3, int(r["有效段数"])) or len(
            {v["段落编号"] for v in selected}
        ) != len(selected):
            raise ValueError("Incorrect selected passages: " + tick)
        values = [float(v["业务锚点相似度"]) for v in selected]
        if not all(-1 <= x <= 1 for x in values) or values != sorted(values, reverse=True):
            raise ValueError("Invalid cosine similarities: " + tick)
        if f"{mean(values):.6f}" != r["BGE语义强度"]:
            raise ValueError("BGE mismatch: " + tick)
    print(
        f"OK: {len(features)} unique firms, {sum(map(len, scores.values()))} selected passages; no labels exposed."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v01")
    check(ROOT / "03_数据与程序" / "文本交付" / p.parse_args().version)
