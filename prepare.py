"""Build analysis inputs offline in the package directory. Python 3.10+."""

import argparse
import collections
import csv
import json
import math
import re
import statistics
from pathlib import Path

from review import BACKGROUND, CONTEXT, PRIORITY, get_roe, hits, review_sentence

here = Path(__file__).resolve().parent


def read(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(root, name):
    return json.loads((root / name).read_text(encoding="utf8"))


def write(output_dir, name, fields, rows):
    with (output_dir / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split(","))
        for row in rows:
            assert len(row) == len(fields.split(","))
            w.writerow(
                [
                    "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                    for v in row
                ]
            )


def prices(root, code):
    ls = read(root, "行情/" + code + ".csv")
    assert len(ls) == len({r["date"] for r in ls}) and len({r["field"] for r in ls}) == 1
    p = {
        r["date"]: float(r["close"]) for r in ls if float(r["volume"]) > 0 and float(r["close"]) > 0
    }
    return p, ls[0]["field"]


def car(prices_i, market, dates, begin, end):
    if not set(dates[begin - 1 : end + 1]).issubset(prices_i):
        return None
    return round(
        100
        * sum(
            prices_i[dates[j]] / prices_i[dates[j - 1]] - market[dates[j]] / market[dates[j - 1]]
            for j in range(begin, end + 1)
        ),
        6,
    )


# Compare CSV records, tolerating platform-specific rounding in numeric cells.
def same(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-9)
    except (ValueError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description="Offline reconstruction of the study tables.")
    parser.add_argument(
        "--data", type=Path, default=here, help="Directory containing the input snapshot"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check rebuilt tables against the supplied snapshot"
    )
    args = parser.parse_args()
    root = args.data.resolve()
    corrections = json.loads((here / "roe_sources.json").read_text(encoding="utf8"))
    output_dir = root / "复算输出"
    rebuild(root, output_dir, corrections)
    if args.verify:
        verify(root, output_dir)


def rebuild(root, output_dir, corrections):
    """Reconstruct the seven tables without reading CLI state or changing the inputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    market, _ = prices(root, "000300")
    dates = sorted(market)
    t = dates.index("2026-11-17")
    h = dates.index("2026-11-09")
    pre = dates[h - 20 : h + 1]
    assert dates[t - 1] == "2026-11-16" and dates[t + 19] == "2026-12-14"
    bs, inc, urls = map(
        lambda name: load(root, name), ["balance.json", "profit.json", "report_urls.json"]
    )
    theme = re.compile("具身智能|人形机器人")
    cut = "2026-11-09"
    pool = read(root, "pool.csv")
    codes = {row["代码"] for row in pool}
    if not codes or len(codes) != len(pool):
        raise ValueError("Empty or duplicated pool")
    if not codes.issubset(bs.keys() & inc.keys() & urls.keys()):
        raise ValueError("Incomplete input snapshot. Check fetch.py and fundamentals.py.")
    triage = []
    evidence, coverage, signals, controls, returns, labels, tagged = [], [], [], [], [], [], []
    for info in pool:
        code, name = info["代码"], info["简称"]
        tick = code + (".SH" if code.startswith("6") else ".SZ")
        text = (root / "半年报章节" / (code + ".txt")).read_text(encoding="utf8")
        assert re.match(r"【PDF页\d+】\s*第三节\s*管理层讨论与分析", text) and len(text) > 3800
        date = urls[code].split("/")[-2]
        assert date < cut
        s = re.sub(r"\s+", "", text)
        nr, ne = s.count("人形机器人"), s.count("具身智能")
        rel = bool(nr + ne)
        part = bool(re.search("灵巧手|一体化关节", s))
        rows = list(hits(text))
        joint = len(rows)
        tags = collections.Counter(reason for _, _, reason in rows)
        for pg_no, sentence, flag in rows:
            triage.append([tick, name, pg_no, flag, sentence, urls[code] + "#page=" + str(pg_no)])
        for pg in text.split("【PDF页")[1:]:
            page, body = pg.split("】", 1)
            body = re.sub(r"\s+", "", body)
            for z in re.split("[。！？；]", body):
                m = theme.search(z)
                if not m:
                    continue
                hint = review_sentence(z) or "仅主题命中，需结合上下文"
                evidence.append(
                    [
                        tick,
                        name,
                        int(page),
                        z[max(0, m.start() - 85) : m.end() + 160],
                        urls[code] + "#page=" + page,
                        hint,
                    ]
                )
        prices_i, field = prices(root, code)

        vals = [car(prices_i, market, dates, t, t + w - 1) for w in [1, 3, 5, 20]]
        outcomes = [
            car(prices_i, market, dates, t - 5, t - 1),
            *vals,
            car(prices_i, market, dates, t + 5, t + 19),
        ]
        reason = []
        if field != "qfqday":
            reason.append("复权待核")
        if not set(pre).issubset(prices_i):
            reason.append("前20日缺失")
        if vals[1] is None or vals[2] is None:
            reason.append("主窗口缺失")
        if set(pre).issubset(prices_i):
            momentum = 100 * (prices_i[pre[-1]] / prices_i[pre[0]] - 1)
            volatility = statistics.stdev(
                [100 * (prices_i[b] / prices_i[a] - 1) for a, b in zip(pre, pre[1:])]
            )
        else:
            momentum = volatility = None
        bal, prof = bs[code], inc[code]
        lastdate = max(
            bal["NOTICE_DATE"][:10], prof["NOTICE_DATE"][:10], str(prof["UPDATE_DATE"] or "")[:10]
        )
        roe, origin = get_roe(code, prof, corrections, cut)
        assets = bal["TOTAL_ASSETS"]
        financials = [
            bal["INDUSTRY_NAME"] or None,
            math.log(assets) if assets is not None and assets > 0 else None,
            bal["DEBT_ASSET_RATIO"],
            roe,
            prof["YSTZ"],
        ]
        if lastdate > cut:
            financials = [None] * 5
            origin = "截止日后，未使用"
            reason.append("三季报日期晚于截止日")
        elif None in financials:
            reason.append("三季报字段缺失")
        valid = int(not reason)
        coverage.append(
            [
                tick,
                name,
                info["持仓来源"],
                date,
                nr,
                ne,
                int(rel),
                int(part),
                joint,
                len(prices_i),
                field,
                lastdate,
                valid,
                "、".join(reason),
                int(vals[-1] is not None),
                urls[code],
                tags[BACKGROUND],
                tags[CONTEXT],
                tags[PRIORITY],
            ]
        )
        signals.append(
            [tick, name, len(s), nr, ne, round(10000 * (nr + ne) / len(s), 6), joint, int(part)]
        )
        controls.append(
            [
                tick,
                name,
                valid,
                momentum,
                volatility,
                *financials,
                origin,
                corrections[code]["url"] if origin.startswith("三季报原文") else "",
            ]
        )
        returns.append([tick, name, valid, field, *outcomes])
        labels.append([tick, name, urls[code], "", "", "", "", ""])
        tagged.append(
            {
                "全体": True,
                "主表可用": valid,
                "命中": rel,
                "原始同句命中": joint > 0,
                "部件": part,
                "有3日": vals[1] is not None,
                "有5日": vals[2] is not None,
                "有20日": vals[3] is not None,
                "可用且命中": valid and rel,
                "可用且原始同句命中": valid and joint > 0,
                "可用且优先核实": valid and tags[PRIORITY] > 0,
                "可用且20日": valid and vals[-1] is not None,
                "前复权": field == "qfqday",
                "人形": nr > 0,
                "具身": ne > 0,
            }
        )
    write(
        output_dir,
        "01_公司覆盖.csv",
        "代码,简称,来源主题,半年报披露日,人形机器人,具身智能,任一命中,灵巧手或一体化关节,主题与进展同句数,有量交易日数,行情字段,财务最近日期,主表可用,排除原因,20日完整,报告链接,行业统计预测句数,计划否定能力句数,优先核实句数",
        coverage,
    )
    write(
        output_dir,
        "02_待标注公司.csv",
        "代码,简称,半年报,涉及产品,最高披露阶段,证据页序,证据原句,疑点或分歧",
        labels,
    )
    write(
        output_dir,
        "03_待复核片段.csv",
        "代码,简称,PDF页序,命中位置附近的片段未标注,原文链接,按页核查提示非标签",
        evidence,
    )
    write(
        output_dir,
        "04_词频基线.csv",
        "代码,简称,去空白字符数含页眉,人形机器人次数,具身智能次数,每万字符次数,主题词和进展词同句数,部件词命中",
        signals,
    )
    write(
        output_dir,
        "05_事前变量.csv",
        "代码,简称,主表可用,前20日收益率_pct,前20日日波动率_pct,行业参考,总资产自然对数,资产负债率_pct,加权ROE_pct,营收同比_pct,ROE来源,ROE核验链接",
        controls,
    )
    write(
        output_dir,
        "06_市场反应.csv",
        "代码,简称,主表可用,行情字段,公告前5日CAR,首日CAR,3日CAR,5日CAR,20日CAR,第6至20日CAR",
        returns,
    )
    write(
        output_dir,
        "07_同句风险复核.csv",
        "代码,简称,主题词所在PDF页,核查提示非标签,原始同句文本,原文链接",
        triage,
    )
    out = {k: sum(int(r[k]) for r in tagged) for k in tagged[0]}
    out["句级核查提示"] = dict(collections.Counter(r[3] for r in triage))
    out["按页候选片段"] = len(evidence)
    out["排除"] = dict(collections.Counter(x[13] for x in coverage if x[13]))
    out["最早披露"] = min(x[3] for x in coverage)
    out["最晚披露"] = max(x[3] for x in coverage)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (output_dir / "counts.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8"
    )


def verify(root, output_dir):
    tables = sorted(output_dir.glob("0?_*.csv"))
    if len(tables) != 7:
        raise ValueError("Expected seven generated tables")
    for p in tables:
        a, b = read(root, p.name), read(root, p)
        if len(a) != len(b) or any(
            x.keys() != y.keys() or not all(same(x[k], y[k]) for k in x) for x, y in zip(a, b)
        ):
            raise ValueError("Reproduction mismatch: " + p.name)
    if load(root, "counts.json") != load(output_dir, "counts.json"):
        raise ValueError("Reproduction mismatch: counts.json")
    print("OK - 7 tables and counts match.")


if __name__ == "__main__":
    main()
