"""Make a private D worksheet and a read-only evidence index without outcome data."""

import re
from collections import defaultdict
from html import escape
from pathlib import Path
from string import Template

from blind_forms import COLUMNS, refresh
from corpus import PILOT, rows, save
from handoff import keyed

# These cues add page links for manual reading only. They never enter the model.
PRODUCTS = re.compile(
    r"四足(?:智能)?机器人|机器狗|机械狗|(?:割草|剪草|除草)(?:智能)?机器人|机器人割草机"
    r"|灵巧手|仿生机器人|双足机器人|足式机器人"
)
FUNCTIONS = re.compile(r"视觉感知|导航定位|定位导航|运动控制|感知控制|核心零部件|软件解决方案")


def product_pages(chapter: str) -> set[int]:
    """Find product mentions even when both of the original search terms are absent."""
    parts = re.split(r"【PDF页(\d+)】", chapter)
    pages = set()
    for page, text in zip(parts[1::2], parts[2::2]):
        for sentence in re.split("[。！？；]", re.sub(r"\s+", "", text)):
            if PRODUCTS.search(sentence) or ("机器人" in sentence and FUNCTIONS.search(sentence)):
                pages.add(int(page))
                break
    return pages


def worksheet(companies: dict, previous: Path | None) -> list[dict]:
    """Preserve the original D order and edits. Never consult the other person's file."""
    old = list(keyed(rows(previous))) if previous else []
    if not set(old) <= companies.keys():
        raise ValueError("原 D 表含新版名单以外的公司")
    ordered = old + sorted(companies.keys() - set(old), key=lambda k: (k[:6] not in PILOT, k))
    records = [
        {
            "批次": "试标" if code[:6] in PILOT else "待核",
            "代码": code,
            "简称": companies[code]["简称"],
            "半年报": companies[code]["半年报"],
        }
        for code in ordered
    ]
    if previous:
        return refresh(previous, records, COLUMNS)
    return [{key: r.get(key, "") for key in COLUMNS} for r in records]


def evidence(snapshot: Path, delivery: Path, companies: dict) -> dict:
    """Page numbers only for semantic hits. Suppress model ranks, scores and prompts."""
    by_page = defaultdict(lambda: defaultdict(list))
    for row in rows(snapshot / "复算输出/03_待复核片段.csv"):
        by_page[row["代码"]][int(row["PDF页序"])].append(row["命中位置附近的片段未标注"])
    for row in rows(delivery / "BGE入选段落.csv"):
        by_page[row["代码"]].setdefault(int(row["证据页序"]), [])
    for code in companies:
        chapter = snapshot / "半年报章节" / f"{code[:6]}.txt"
        for page in product_pages(chapter.read_text(encoding="utf8")):
            by_page[code].setdefault(page, [])
    if set(by_page) != set(companies):
        raise ValueError("页码索引与公司名单不匹配")
    return by_page


def company_section(number: int, company: dict, pages: dict) -> str:
    code, name = company["代码"], company["简称"]
    url = company["半年报"]
    if not url.startswith("https://static.cninfo.com.cn/finalpage/"):
        raise ValueError("请核对半年报链接来源")
    page_links, snippets = [], []
    for page, texts in sorted(pages.items()):
        link = (
            f'<a target="_blank" rel="noreferrer" href="{escape(url)}#page={page}">第 {page} 页</a>'
        )
        page_links.append(link)
        snippets.extend(f"<p>{link}{escape(text)}</p>" for text in texts)
    trial = company["批次"] == "试标"
    return (
        f'<details data-name="{escape(code + name)}" data-pilot="{int(trial)}">'
        f"<summary>{number:03d}　{escape(name)}　<small>{escape(code)}</small>"
        f"<em>{'试标' if trial else '待核'}</em></summary>"
        f"<div><b>原页</b>　{' '.join(page_links)}</div>"
        f'<div><a href="../snapshot/半年报章节/{code[:6]}.txt" target="_blank">查看本地完整章节</a>'
        f'<a href="{escape(url)}" target="_blank" rel="noreferrer">打开半年报</a></div>'
        + ("".join(snippets) or "<p>没有关键词片段。请查阅相关页及完整章节，留意同义表述。</p>")
        + "</details>"
    )


def build(workspace: Path, delivery: Path, previous: Path | None) -> Path:
    snapshot = workspace / "snapshot"
    companies = keyed(rows(snapshot / "复算输出/02_待标注公司.csv"))
    folder = workspace / "review"
    output = folder / "D_公司标注.csv"
    if previous is not None and previous.name != output.name:
        raise ValueError("请传入本人 D_公司标注.csv")
    form = worksheet(companies, output if output.exists() else previous)
    pages = evidence(snapshot, delivery, companies)
    sections = [company_section(i, row, pages[row["代码"]]) for i, row in enumerate(form, 1)]
    template = Template(Path(__file__).with_name("blind.html").read_text(encoding="utf8"))
    html = template.substitute(total=len(form), companies="\n".join(sections))
    # An existing local worksheet is never overwritten; use a new workspace for a new roster.
    if output.exists() and set(keyed(rows(output))) != set(companies):
        raise ValueError("已有 D 表与名单不同，请换工作目录")
    if not output.exists():
        save(output, form)
    index = folder / "盲标索引.html"
    index.write_text(html, encoding="utf8")
    print(f"个人工作表共 {len(form)} 家，试标 {sum(r['批次'] == '试标' for r in form)} 家", index)
    return index
