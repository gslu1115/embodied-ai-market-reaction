"""Read every end-of-period equity table in §7.3 of the selected ETF reports."""

import csv
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = re.compile(r"(?m)^\s*7\.3\s*期末")
END = re.compile(r"(?m)^\s*7\.4\s*(?:报告|期)")
SUB = re.compile(r"(?m)^\s*(7\.3\.\d+)\s*期末")
ROW = re.compile(
    r"(?m)^\s*(\d{1,4})\s+(\d{6})\s+([^\n]{2,18}?)\s+"
    r"[\d,]+(?:\.00)?\s+[\d,.]+\s+(\d+\.\d\d)(?=[%％\s]|$)"
)
MIN_WEIGHT = Decimal("0.10")


def parse(text):
    """Preserve the source subheading; row numbers restart in each subtable."""
    head = list(START.finditer(text))
    if not head:
        raise ValueError("Missing §7.3")
    start = head[-1].end()
    end = END.search(text, start)
    if not end:
        raise ValueError("Missing §7.4 boundary")
    chunks = SUB.split(text[start : end.start()])
    parsed = []
    for pos in range(0, len(chunks), 2):
        section = chunks[pos - 1] if pos else "7.3"
        rows = ROW.findall(chunks[pos])
        if [int(r[0]) for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Nonconsecutive ranks in {section}")
        for rank, code, name, weight in rows:
            if code.startswith(("0", "3", "6")) and Decimal(weight) >= MIN_WEIGHT:
                parsed.append(
                    (section, rank, code, name.strip().replace(" ", ""), weight)
                )
    if not parsed:
        raise ValueError("No eligible holdings, check source format")
    return parsed


def main():
    import fitz

    funds = json.loads((ROOT / "funds.json").read_text(encoding="utf8"))
    pool, links = {}, []
    for fund, url in funds.items():
        with fitz.open(ROOT / "持仓来源" / (fund + ".pdf")) as doc:
            text = "\n".join(page.get_text() for page in doc)
        for section, rank, code, name, weight in parse(text):
            rec = pool.setdefault(code, [name, []])
            if fund not in rec[1]:
                rec[1].append(fund)
            links.append([code, name, fund, rank, weight, url, section])
    with (ROOT / "pool.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["代码", "简称", "持仓来源"])
        for code, (name, funds) in pool.items():
            writer.writerow([code, name, "、".join(funds)])
    with (ROOT / "holdings.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "代码",
                "简称",
                "基金主题",
                "原表排序",
                "权重百分比",
                "基金中报",
                "持仓小节",
            ]
        )
        writer.writerows(links)
    print(f"{len(links)} eligible holdings, {len(pool)} unique issuers")


if __name__ == "__main__":
    main()
