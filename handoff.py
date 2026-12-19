"""Export the A → B contract without promoting automated suggestions to human labels."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from corpus import CACHE, RESULTS, ROOT, rows, save

FIELDS = "代码,简称,关键词频率,BGE语义强度,业务阶段,分组,模型预测阶段,标注状态,数据集,报告字符数,人形机器人次数,具身智能次数,进展同句数,有效段数,严格交付,备注".split(
    ","
)
LABELS = "代码,简称,B原始编码,D原始编码,业务阶段,标注状态,涉及产品,证据页序,证据原句,原文链接,严格交付,判定理由".split(
    ","
)
GROUP = {
    "": "",
    "0": "无明确业务",
    "1": "研发组",
    "2": "验证交付组",
    "3": "验证交付组",
    "U": "待定",
}


def tables(data):
    return data if (data / "01_公司覆盖.csv").exists() else data / "复算输出"


def keyed(records, expected=None):
    index = {}
    for r in records:
        k = r["代码"].strip()
        if k in index or not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", k):
            raise ValueError("Invalid or duplicate ticker " + k)
        index[k] = r
    if expected is not None and set(index) != set(expected):
        raise ValueError(f"Inconsistent universe: {sorted(set(expected) ^ set(index))}")
    return index


def label_row(base, b, d, decision):
    """Only explicit, jointly confirmed adjudication records may lock a stage."""
    tick = base["代码"]
    x, y = b.get("阶段编码", "").strip(), d.get("阶段编码", "").strip()
    if x not in GROUP or y not in GROUP:
        raise ValueError(tick + " invalid reviewer code")
    stage = decision.get("最终编码", "").strip()
    confirmed = decision.get("双方已确认", "").strip() == "是"
    if stage not in GROUP:
        raise ValueError(tick + " invalid stage")
    if confirmed and not (x and y and stage):
        raise ValueError(tick + " incomplete dual review")
    if not confirmed:
        stage = ""
    status = "已冻结" if stage else "待复核" if x or y or decision.get("最终编码") else "未审阅"
    result = {k: "" for k in LABELS}
    result.update(
        代码=tick, 简称=base["简称"], B原始编码=x, D原始编码=y, 业务阶段=stage, 标注状态=status
    )
    if not stage:
        return result
    proof = b if x == stage else d if y == stage else {}
    for key in ("涉及产品", "证据页序", "证据原句"):
        result[key] = decision.get(key, "").strip() or proof.get(key, "").strip()
    result["判定理由"] = decision.get("判定理由", "").strip()
    if not result["判定理由"]:
        raise ValueError(tick + " missing rationale")
    result["原文链接"] = base["报告链接"]
    if stage in ("1", "2", "3"):
        if not (
            result["涉及产品"]
            and result["证据原句"]
            and re.fullmatch(r"[1-9]\d*", result["证据页序"])
        ):
            raise ValueError(tick + " missing company-specific evidence")
        result["原文链接"] += "#page=" + result["证据页序"]
        result["严格交付"] = "0" if stage in ("1", "2") else decision.get("严格交付", "").strip()
        if result["严格交付"] not in ("0", "1"):
            raise ValueError(tick + " stage 3 requires explicit strict flag")
    return result


def annotations(directory, companies):
    if not directory:
        return [{} for _ in range(3)]
    files = ["B_公司标注.csv", "D_公司标注.csv", "分歧复核.csv"]
    return [keyed(rows(directory / f), companies) for f in files]


def agreement(label_rows):
    pairs = [
        (r["B原始编码"], r["D原始编码"]) for r in label_rows if r["B原始编码"] and r["D原始编码"]
    ]
    n = len(pairs)
    if not n:
        return {"已双标": 0, "一致率": "", "Cohen_kappa": ""}
    a, b = map(Counter, zip(*pairs))
    obs = sum(i == j for i, j in pairs) / n
    exp = sum(a[k] * b[k] for k in a) / (n * n)
    return {"已双标": n, "一致率": obs, "Cohen_kappa": (obs - exp) / (1 - exp) if exp < 1 else ""}


def export(data, target, review_dir=None):
    companies = keyed(rows(tables(data) / "01_公司覆盖.csv"))
    baseline = keyed(rows(tables(data) / "04_词频基线.csv"), companies)
    features = keyed(rows(RESULTS / "语义强度.csv"), companies)
    predictions = keyed(rows(CACHE / "模型结果.csv"), companies)
    b, d, adjudication = annotations(review_dir, companies)
    selected = defaultdict(list)
    for r in rows(RESULTS / "BGE入选段落.csv"):
        selected[r["代码"]].append(float(r["业务锚点相似度"]))
    main, labels, preview = [], [], []
    for tick, base in companies.items():
        kw = baseline[tick]
        sem = features[tick]
        count = int(kw["去空白字符数含页眉"])
        freq = 10000 * (int(kw["人形机器人次数"]) + int(kw["具身智能次数"])) / count
        if abs(freq - float(kw["每万字符次数"])) > 5.01e-7:
            raise ValueError(tick + " frequency mismatch")
        vals = selected[tick]
        if (
            len(vals) != min(3, int(sem["有效段数"]))
            or not vals
            or f"{mean(vals):.6f}" != sem["BGE语义强度"]
        ):
            raise ValueError(tick + " semantic score mismatch")
        lab = label_row(base, b.get(tick, {}), d.get(tick, {}), adjudication.get(tick, {}))
        if lab["业务阶段"] in ("1", "2", "3"):
            text = (data / "半年报章节" / (tick[:6] + ".txt")).read_text(encoding="utf8")
            pages = re.split(r"【PDF页(\d+)】", text)
            page = dict(zip(pages[1::2], pages[2::2])).get(lab["证据页序"], "")
            if re.sub(r"\s+", "", lab["证据原句"]) not in re.sub(r"\s+", "", page):
                raise ValueError(tick + " quote missing on cited page")
        vals = [
            tick,
            base["简称"],
            f"{freq:.6f}",
            sem["BGE语义强度"],
            lab["业务阶段"],
            GROUP[lab["业务阶段"]],
            predictions[tick]["BGE+语境"],
            lab["标注状态"],
            sem["数据集"],
            count,
            kw["人形机器人次数"],
            kw["具身智能次数"],
            kw["主题词和进展词同句数"],
            sem["有效段数"],
            lab["严格交付"],
            "",
        ]
        row = dict(zip(FIELDS, vals, strict=True))
        main.append(row)
        labels.append(lab)
        hidden = row.copy()
        for key in ("业务阶段", "分组", "模型预测阶段", "严格交付"):
            hidden[key] = ""
        preview.append(hidden)
    save(target / "文本特征_联调.csv", preview)
    save(target / "文本特征.csv", main)
    save(target / "阶段标签.csv", labels)
    stats = {
        "总数": len(main),
        **{k: sum(r["标注状态"] == k for r in main) for k in ("未审阅", "待复核", "已冻结")},
        **{"阶段" + k: sum(r["业务阶段"] == k for r in main) for k in ("0", "1", "2", "3", "U")},
        "缺失语义数": sum(not r["BGE语义强度"] for r in main),
        **agreement(labels),
    }
    save(target / "交接验收.csv", [stats])
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "private" / "文本交付" / "v01")
    args = parser.parse_args()
    export(args.data, args.out, args.reviews)
