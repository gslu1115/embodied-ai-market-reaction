"""Generate identical blind review tasks; keep existing edits by market code."""

import argparse
import hashlib
from pathlib import Path

from corpus import PILOT, rows, save
from handoff import keyed, tables

COLUMNS = "批次 代码 简称 半年报 涉及产品 阶段编码 证据页序 证据原句 疑点或分歧".split()
ARBITRATION = "代码 简称 B原始编码 D原始编码 最终编码 复核原文与页码 判定理由 涉及产品 证据页序 证据原句 严格交付 双方已确认".split()


def refresh(path, records, fields):
    old = keyed(rows(path)) if path.exists() else {}
    if not old.keys() <= keyed(records).keys():
        raise ValueError("Unmatched old codes in " + path.name)
    columns = list(dict.fromkeys(fields + [k for r in old.values() for k in r]))
    return [{f: r.get(f, old.get(r["代码"], {}).get(f, "")) for f in columns} for r in records]


def build(data, target):
    data = tables(data)
    pool = rows(data / "02_待标注公司.csv")
    companies = keyed(pool)
    old = target / "B_公司标注.csv"
    order = list(keyed(rows(old))) if old.exists() else []
    new = sorted(
        companies.keys() - set(order),
        key=lambda x: (x[:6] not in PILOT, hashlib.sha256(x.encode()).digest()),
    )
    order += new
    base = [
        {
            "批次": "试标" if k[:6] in PILOT else "待核",
            "代码": k,
            "简称": companies[k]["简称"],
            "半年报": companies[k]["半年报"],
        }
        for k in order
    ]
    changes = {}
    for name in ("B_公司标注.csv", "D_公司标注.csv"):
        changes[name] = refresh(target / name, base, COLUMNS)
    changes["分歧复核.csv"] = refresh(
        target / "分歧复核.csv", [{"代码": r["代码"], "简称": r["简称"]} for r in base], ARBITRATION
    )
    for name, content in changes.items():
        save(target / name, content)
    snippets = rows(data / "03_待复核片段.csv")
    safe = ["代码", "简称", "PDF页序", "命中位置附近的片段未标注", "原文链接"]
    save(target / "候选片段_附原文链接.csv", [{k: s[k] for k in safe} for s in snippets])
    print(
        "Blind forms:",
        len(order),
        "including",
        sum(k[:6] in PILOT for k in order),
        "pilot companies",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.data, args.out)
