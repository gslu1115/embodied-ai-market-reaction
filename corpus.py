"""Company-safe segmentation and a deterministic development/test split."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "work"
RESULTS = ROOT / "results"
PILOT = set(
    "688343 300607 688160 300590 600728 605389 002777 301396 002249 002179 300115 603501".split()
)
KNOWN_CASES = {"688290", "002979", "301413", "688795", "300100", "300660"}
SEED = "embodied-h1-v2"
THEME = re.compile(
    "具身智能|人形机器人|人形仿生机器人|具身机器人|具身大脑|灵巧手|双足机器人|仿人机器人|仿生人形|机器人一体化关节|具身模型|人形机器人的?关节"
)
PAGE = re.compile(r"【PDF页(\d+)】")
HEADER = re.compile(
    r"^.{0,54}2026年半年度报告(?:全文)?$|^第?\d+(?:/\d+|页共\d+页)?$|^第[三四]节|^单位[:：]|^□|^√"
)
TITLE = re.compile(
    r"^(?:[一二三四五六七八九十]+[、.]|[（(][一二三四五六七八九十0-9]+[)）]|\d{1,2}、)"
)
PUNCT = re.compile(r"[。！？；;]")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "@", "-")) else v)
                    for k, v in row.items()
                }
            )


def split_companies(pool):
    remaining = [r["代码"] for r in pool if r["代码"] not in PILOT | KNOWN_CASES]
    remaining.sort(key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).digest())
    test = set(remaining[: round(len(remaining) * 0.25)])
    return {
        r["代码"]: ("试标" if r["代码"] in PILOT else "测试" if r["代码"] in test else "开发")
        for r in pool
    }


def table_line(line):
    digits = sum(ch.isdigit() for ch in line)
    return bool(
        re.fullmatch(r"[-+（）()\d,.%/—无不适用]+", line)
        or (digits >= 5 and digits / len(line) > 0.42 and not THEME.search(line))
        or re.match(
            r"^(?:本报告期|上年同期|合计|项目|期末余额|上期金额|年初余额|比上年同期增减)$", line
        )
    )


def paragraphs(raw):
    parts = PAGE.split(raw)
    for pg, body in zip(parts[1::2], parts[2::2]):
        buf = ""
        for source in body.splitlines():
            line = re.sub(r"[\s\ufffd\ue000-\uf8ff]+", "", source)
            if not line or HEADER.search(line):
                continue
            skip = table_line(line)
            if (skip or TITLE.match(line)) and buf:
                yield int(pg), buf
                buf = ""
            if skip:
                continue
            if len(line) < 10 and not buf and not THEME.search(line) and not PUNCT.search(line):
                continue
            buf += line
            if PUNCT.search(buf[-1:]) or len(buf) > 480:
                yield int(pg), buf
                buf = ""
        if buf:
            yield int(pg), buf


def slices(text, limit=205):
    while len(text) > limit:
        cut = max(text.rfind(mark, 110, limit) for mark in "，、：,")
        cut = limit if cut < 0 else cut + 1
        yield text[:cut]
        text = text[cut:]
    if text:
        yield text


def passages(raw):
    seen = set()
    for pg, para in paragraphs(raw):
        sentences = [s for s in PUNCT.split(para) if len(s) >= 6]
        for i, s in enumerate(sentences):
            # Keep a short adjacent clause when it identifies the product or actor.
            if len(s) < 105 and i + 1 < len(sentences) and len(s) + len(sentences[i + 1]) <= 185:
                s = s + "。" + sentences[i + 1]
            for chunk in slices(s):
                if len(chunk) < 14 or len(re.findall(r"[\u4e00-\u9fff]", chunk)) < 9:
                    continue
                key = chunk
                if not key or key in seen:
                    continue
                seen.add(key)
                yield pg, chunk


def corpus(data):
    pool = rows(ROOT / "pool.csv")
    split = split_companies(pool)
    urls = json.loads((ROOT / "report_urls.json").read_text(encoding="utf8"))
    out = []
    for r in pool:
        c = r["代码"]
        raw = (data / "半年报章节" / f"{c}.txt").read_text(encoding="utf8")
        start = len(out)
        for pg, text in passages(raw):
            key = hashlib.sha256(f"{c}|{pg}|{text}".encode()).hexdigest()[:16]
            out.append(
                dict(
                    code=c,
                    id=key,
                    name=r["简称"],
                    page=pg,
                    text=text,
                    split=split[c],
                    url=urls[c] + "#page=" + str(pg),
                )
            )
        if len(out) == start:
            raise ValueError(f"{c} has no usable text")
    return out
