"""Run with python fetch.py in a Python environment with requests and PyMuPDF."""

import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz
import requests

ROOT = Path(__file__).resolve().parent
CNI = "https://www.cninfo.com.cn"
QUERY = CNI + "/new/hisAnnouncement/query"
STATIC = "https://static.cninfo.com.cn/"
HEAD = {
    "Referer": CNI + "/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "User-Agent": "Mozilla/5.0",
}
TEXT = ROOT / "半年报章节"
PRICE = ROOT / "行情"


def get(url, post=None):
    for i in range(3):
        try:
            r = (
                requests.get(url, timeout=18)
                if post is None
                else requests.post(url, data=post, headers=HEAD, timeout=15)
            )
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(1 + i)


def sample():
    with (ROOT / "pool.csv").open(encoding="utf-8-sig") as f:
        return [row["代码"] for row in csv.DictReader(f)]


def discover(codes):
    cache = ROOT / "report_urls.json"
    urls = json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
    missing = [c for c in codes if c not in urls]
    if not missing:
        return urls
    ids = {
        k["code"]: k["orgId"] for k in get(CNI + "/new/data/szse_stock.json").json()["stockList"]
    }
    missing = [c for c in missing if c in ids]

    def query(group):
        symbols = ";".join(c + "," + ids[c] for c in group)
        q = dict(
            pageNum=1,
            pageSize=30,
            column="szse",
            tabName="fulltext",
            plate="",
            stock=symbols,
            searchkey="",
            secid="",
            category="category_bndbg_szsh",
            trade="",
            seDate="2026-07-01~2026-09-15",
            sortName="",
            sortType="",
            isHLtitle="true",
        )
        a = get(QUERY, q).json().get("announcements") or []
        for k in sorted(a, key=lambda v: (v["announcementTime"], -v["adjunctSize"])):
            c = k["secCode"]
            t = k["announcementTitle"].replace(" ", "")
            if (
                c in group
                and "2026年半年度报告" in t
                and not re.search(
                    "摘要|英文|更正|修订|翻译|说明|取消|核查|公告|补充|提示|审议|意见", t
                )
                and str(k["adjunctUrl"]).lower().endswith("pdf")
            ):
                urls.setdefault(c, STATIC + k["adjunctUrl"])
        cache.write_text(json.dumps(urls, indent=2, ensure_ascii=False), encoding="utf8")
        time.sleep(0.35)

    for i in range(0, len(missing), 10):
        query(missing[i : i + 10])
    print("group query", len(urls), flush=True)
    for c in missing:
        if c not in urls and c in ids:
            query([c])
    return urls


def extract(c, url, root=ROOT):
    if not url or not url.startswith(STATIC + "finalpage/2026-0"):
        return
    target = root / "半年报章节" / (c + ".txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    local = root / "核验依据" / (c + "_2026H1.pdf")
    content = local.read_bytes() if local.exists() else get(url).content
    with fitz.open(stream=content, filetype="pdf") as d:
        pages = []
        for i in range(len(d)):
            t = d[i].get_text()
            pages.append("【PDF页" + str(i + 1) + "】\n" + t)
            if i > 7 and re.search(r"(?m)^\s*第四节\s*(公司治理|环境|重要事项|可持续发展)", t):
                break
    s = "\n".join(pages)
    starts = list(re.finditer(r"(?m)^第三节\s*管理层讨论与分析\s*$", s))
    if not starts:
        print("check heading", c, flush=True)
        return
    a = starts[0].start()
    b = re.search(r"(?m)^\s*第四节\s*(公司治理|环境|重要事项|可持续发展)", s[a:])
    if not b:
        print("check end", c, flush=True)
        return
    chapter = s[s.rfind("【PDF页", 0, a) :].split("\n", 1)[0] + "\n" + s[a : a + b.start()]
    target.write_text(chapter, encoding="utf8")


def prices(c, root=ROOT):
    target = root / "行情" / (c + ".csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    sz = ("sh" if c.startswith("6") or c == "000300" else "sz") + c
    url = (
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
        + sz
        + ",day,2026-09-01,2026-12-17,150,qfq"
    )
    data = get(url).json()["data"][sz]
    field = "qfqday" if data.get("qfqday") else "day"
    rows = data.get(field)
    if not rows or rows[0][0] < "2026-09-01":
        raise ValueError(f"Missing or out-of-range prices: {c}")
    with target.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["date", "open", "close", "high", "low", "volume", "field"])
        for r in rows:
            w.writerow(r[:6] + [field])


def collect(args):
    c, url = args
    try:
        prices(c)
    except Exception as e:
        print("prices", c, str(e)[:120], flush=True)
    try:
        extract(c, url)
    except Exception as e:
        print("chapter", c, str(e)[:120], flush=True)
    time.sleep(0.32)


if __name__ == "__main__":
    codes = sample()
    urls = discover(codes)
    print("PDF sources", len(urls), set(codes) - set(urls), flush=True)
    jobs = [
        (c, urls.get(c))
        for c in ["000300"] + codes
        if not (PRICE / (c + ".csv")).exists()
        or (c != "000300" and not (TEXT / (c + ".txt")).exists())
    ]
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(collect, jobs)):
            if (i + 1) % 50 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    print(
        "chapters",
        len(list(TEXT.glob("*.txt"))),
        "prices including index",
        len(list(PRICE.glob("*.csv"))),
    )
