"""Source-specific YTD ROE repairs and sentence-level triage. No firm labels."""

import re

THEME = re.compile(r"人形机器人|具身智能")
STAGE = re.compile(r"送样|小批量|批量|交付|出货|定点|供货|客户验证|订单|量产")
INDUSTRY = re.compile(
    r"(?:全球|全国|中国|国内|行业|全行业).{0,14}(?:人形机器人|具身智能).{0,14}(?:出货|产量|销量)"
    r"|(?:行业|产业|业内|业界|市场).{0,18}(?:量产元年|量产兑现|量产加速|元年|交付时代)"
    r"|(?:出货量|产量|销量).{0,8}(?:预计|预测|有望)"
    r"|(?:据|根据|引用|工信部|机构|研究院|咨询|摩根士丹利|高盛|SAG|Omdia).{0,45}(?:统计|预测|预计|报告|数据显示)"
    r"|(?:预计|预测|有望).{0,22}(?:全球|国内|中国|行业|全行业|人形机器人).{0,18}(?:出货|销量|产量|交付)"
    r"|(?:人形机器人|具身智能).{0,10}(?:行业|产业).{0,18}(?:迈向|进入|步入|转向|走向|加速|量产)"
    r"|(?:全球|全国|国内|行业).{0,8}出货量|金属切削机床新增订单"
)
FUTURE = re.compile(
    r"(?:未来|拟|计划|有望|力争|预计|将持续|将向|将布局).{0,22}(?:具身智能|人形机器人|批量|交付|量产|送样)"
    r"|(?:尚未|暂无|没有|未曾|仍未|尚无|未实现|未取得|不涉及).{0,16}(?:批量|订单|客户验证|交付|量产|出货|供货|送样|定点)"
    r"|(?:量产|交付|供货|出货).{0,6}(?:能力|优势|准备|周期|规划|产能|储备|网络|测试|路径)"
    r"|(?:为后续|为未来|有望|风险|尚处于|产能储备|做好准备|批量产出|测量产品|批量输出|量产元年)"
)
COMPANY = re.compile(r"本公司|公司|本集团|子公司|我们|旗下|本企业|集团|我司")
ACTION = re.compile(
    r"(?:已|完成|实现|获得|取得|进入|正在|目前|签订|达成|持续|开展|进行|联合|向).{0,36}"
    r"(?:送样|定点|客户验证|小批量验证|小批量生产|小批量供货|批量订单|批量生产|批量供货|批量交付|批量出货|量产交付|量产供货|量产出货|获得.{0,20}订单)"
    r"|(?:报告期内|本期).{0,16}(?:公司|子公司).{0,12}(?:交付|出货|已实现量产|已获订单)"
)
BACKGROUND = "行业统计或预测"
CONTEXT = "计划、否定或能力表述"
PRIORITY = "优先核实主体和产品"
UNCERTAIN = "上下文待核"


def review_sentence(text):
    """Suppress common false leads from the priority queue, never infer a stage."""
    if not (THEME.search(text) and STAGE.search(text)):
        return None
    # Industry background and an actual company disclosure may share a sentence.
    # Give a bounded positive clause priority only when the actor and action agree.
    for clause in re.split("[，,;]", text):
        if (
            COMPANY.search(clause)
            and not FUTURE.search(clause)
            and not INDUSTRY.search(clause)
            and re.search(
                r"公司(?:成功)?(?:已|与|向|交付约|获得).{0,25}(?:达成批量交付|批量供货|批量订单|承接.{0,12}订单|万件人形机器人|进入客户送样)",
                clause,
            )
        ):
            return PRIORITY
    if INDUSTRY.search(text):
        return BACKGROUND
    if FUTURE.search(text):
        return CONTEXT
    if COMPANY.search(text) and ACTION.search(text):
        return PRIORITY
    return UNCERTAIN


def hits(text):
    """Yield one row per co-occurrence, keeping the original whole-chapter split."""
    flat = re.sub(r"\s+", "", text)
    pages = list(re.finditer(r"【PDF页(\d+)】", flat))
    j = 0
    for m in re.finditer("[^。！？；]+", flat):
        sent = m.group()
        reason = review_sentence(sent)
        if not reason:
            continue
        at = m.start() + THEME.search(sent).start()
        while j + 1 < len(pages) and pages[j + 1].start() <= at:
            j += 1
        yield int(pages[j][1]), sent, reason


def get_roe(code, record, corrections, cutoff):
    """Read third-quarter year-to-date ROE in percentage points, never blanket-fill."""
    source = corrections.get(code)
    value = record["WEIGHTAVG_ROE"]
    if value is not None:
        return value, "数据商快照"
    if not source or source["published"] > cutoff:
        return None, "缺失"
    if (
        record["SECURITY_CODE"] != code
        or record["REPORTDATE"][:10] != source["period"]
        or record["NOTICE_DATE"][:10] != source["published"]
        or (record.get("UPDATE_DATE") or "")[:10] > cutoff
    ):
        return None, "日期或代码不匹配"
    return float(source["ytd_roe_pct"]), "三季报原文（年初至报告期末）"
