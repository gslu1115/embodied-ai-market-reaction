"""Check two AI review rounds against cited pages; do not write human decisions."""

import argparse
import re
from collections import Counter
from pathlib import Path

from corpus import PILOT, ROOT, rows, save
from handoff import agreement, keyed


def verify_quote(tick, record, data):
    if record["阶段"] not in ("0", "1", "2", "3", "U"):
        raise ValueError(tick)
    raw = (data / "半年报章节" / (tick[:6] + ".txt")).read_text(encoding="utf8")
    parts = re.split(r"【PDF页(\d+)】", raw)
    page = dict(zip(parts[1::2], parts[2::2])).get(record["页序"], "")
    quote = re.sub(r"\s+", "", record["原句"])
    if not quote or quote not in re.sub(r"\s+", "", page):
        raise ValueError("Check quote for " + tick)


def combine(data, source, output):
    pool = keyed(rows(data / "02_待标注公司.csv"))
    first = keyed(rows(source / "第一轮.csv"))
    second = keyed(rows(source / "第二轮.csv"), first)
    extra = keyed(rows(source / "补漏.csv"))
    broader = keyed(rows(source / "补查.csv")) if (source / "补查.csv").is_file() else {}
    if set(broader) & (set(first) | set(extra)) or not set(broader) <= pool.keys():
        raise ValueError("Unexpected overlap in additional review")
    resolutions = keyed(rows(source / "差异处置.csv"))
    if set(first) & set(extra) or not (set(first) | set(extra)) <= set(pool):
        raise ValueError("Unexpected coverage in provisional records")
    combined = []
    for tick, info in pool.items():
        a, b = first.get(tick), second.get(tick)
        flag = ""
        stage = ""
        if a:
            verify_quote(tick, a, data)
            verify_quote(tick, b, data)
            origin = "双轮AI复核"
            record = a
            stage = a["阶段"]
            if stage != b["阶段"]:
                resolution = resolutions[tick]
                stage = resolution["建议"]
                if stage not in (a["阶段"], b["阶段"], "U"):
                    raise ValueError(tick + " unknown resolution")
                if stage == b["阶段"]:
                    record = b
                flag = resolution["理由"]
        elif tick in extra:
            record = extra[tick]
            verify_quote(tick, record, data)
            stage = record["阶段"]
            origin = "补漏单审"
        elif tick in broader:
            record = broader[tick]
            verify_quote(tick, record, data)
            stage = record["阶段"]
            origin = "主营及宽词单审"
        else:
            record = {}
            origin = "未检出，未逐家审阅"
        pg = record.get("页序", "")
        combined.append(
            {
                "代码": tick,
                "简称": info["简称"],
                "来源": origin,
                "第一轮": a["阶段"] if a else "",
                "第二轮": b["阶段"] if b else "",
                "AI建议阶段": stage,
                "产品": record.get("产品", ""),
                "页序": pg,
                "原句": record.get("原句", ""),
                "理由": record.get("理由", ""),
                "两轮差异处置": flag,
                "原文链接": info["半年报"] + ("#page=" + pg if pg else ""),
            }
        )
    stats = agreement([{"B原始编码": r["第一轮"], "D原始编码": r["第二轮"]} for r in combined])
    print("AI agreement only:", stats)
    print("Provisional counts:", Counter(x["AI建议阶段"] or "尚未逐家复核" for x in combined))
    save(output / "AI预标注.csv", combined)
    save(
        output / "AI一致性.csv",
        [
            {
                "AI两轮公司数": stats["已双标"],
                "AI两轮一致率": stats["一致率"],
                "AI两轮kappa": stats["Cohen_kappa"],
            }
        ],
    )


def checklist(source, model, semantic, output):
    records = keyed(rows(source))
    preds = keyed(rows(model), records)
    signals = keyed(rows(semantic), records)
    groups = [
        ("试标", lambda r: r["代码"][:6] in PILOT),
        ("两轮不同", lambda r: bool(r["两轮差异处置"])),
        ("补漏", lambda r: r["来源"] == "补漏单审"),
        (
            "模型与预标注不一致",
            lambda r: (
                r["AI建议阶段"] in ("0", "1", "2", "3")
                and r["AI建议阶段"] != preds[r["代码"]]["BGE+语境"]
            ),
        ),
        ("主营补查且相似度高", lambda r: r["来源"] == "主营及宽词单审"),
    ]
    selected = {}
    for (category, criterion), limit in zip(groups, [12, 10, 3, 3, 4]):
        subset = [r for k, r in records.items() if k not in selected and criterion(r)]
        subset.sort(key=lambda r: -float(signals[r["代码"]]["BGE语义强度"]))
        for r in subset[:limit]:
            selected[r["代码"]] = {"抽查原因": category, **r, "抽查编码": "", "抽查意见": ""}
    save(output / "优先抽查.csv", list(selected.values()))
    save(output / "全部分歧.csv", [r for r in records.values() if r["两轮差异处置"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "private" / "抽查")
    args = parser.parse_args()
    combine(args.data, args.source, args.out)
    if (ROOT / "work/模型结果.csv").exists():
        checklist(
            args.out / "AI预标注.csv",
            ROOT / "work/模型结果.csv",
            ROOT / "results/语义强度.csv",
            args.out,
        )
