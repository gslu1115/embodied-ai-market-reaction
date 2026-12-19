"""Evidence checks for the four ordinal disclosure stages."""

import re

import numpy as np

from corpus import THEME
from review import INDUSTRY

SUBJECT = re.compile(r"公司|集团|我们|自研|自主|本企业|旗下|报告期内|子企业|本项目|我司")
PROJECT = re.compile(
    r"研发|开发|布局|聚焦|产品|研制|模组|项目|自主|试制|推出|设计|探索|方案|开发中|技术储备|在研|突破|样机|执行器"
)
MARKET = re.compile(
    r"行业(?!客户|知名客户)|市场规模|产业链|规划纲要|预测|预计|全球|统计|标准体系|研究报告|分析师|白皮书|市场需求|政策|报告显示|根据.*数据|产业发展"
)
RISK = re.compile(
    r"没有|尚未|尚无|并未|并无|暂无|未有|未能|未实现|不涉及|不具备|无法|不确定|有望|若|假设|预计|争取|未来|力争|拟|计划|将于|将向|将实现|将逐步|为后续|准备|储备"
)
CAPABILITY = re.compile(
    r"(?:批量|交付|供货|量产|生产|销售).{0,6}(?:条件|能力|网络|优势|平台|准备|产线|计划|基础|储备|目标|周期|潜力|测试|路径|机会|前提)"
)
TEST = re.compile(
    r"送样|样品交付|样机交付|客户.{0,6}(?:验证|测试|试用|试点)|通过.{0,7}测试|定点|客户认证|小批量(?:试用|验证|测试)|试点应用"
)
SALE = re.compile(
    r"(?:小批量|批量|量产)(?:生产|销售|交付|供货|制造|供应|出货|订单|落地)|(?:已|实现|开始|进入).{0,6}量产|取得.{0,12}订单|获得.{0,20}订单|承接.{0,16}订单|新签订单|已下线|公司交付|产品销售增长|已实现.{0,8}收入|产品已销售|完成.{0,8}交付|签订.{0,8}销售合同"
)
REALIZED = re.compile(
    r"已|完成|实现|正在|当前|目前|进入|推动|进行|开始|截至|通过|取得|处于|报告期|获得|达成|增长|本期|成功|新签|向.{0,18}客户|公司交付"
)
BENCH_SALE = re.compile(r"量产|批量|交付|销售|出货|订单|供货")
BENCH_TEST = re.compile(r"验证|定点|测试|送样")
PART = re.compile(r"灵巧手|关节|丝杠|执行器|机器人|精密零部件|仿生|控制器|传感器|具身")
AMBIGUOUS = re.compile(
    r"调研记录|投资者关系|参股|出资|被投企业|基金份额|持股比例|理财产品|行业预测"
)


def keyword(text):
    if not THEME.search(text):
        return 0
    if BENCH_SALE.search(text):
        return 3
    if BENCH_TEST.search(text):
        return 2
    return 1


def similarity(scores, minimum):
    best = int(np.argmax(scores[1:]))
    return best if max(scores[0], scores[best + 1]) >= minimum else 0


def contextual(text, scores):
    """The actor, relevant product and milestone must cohere in a short context."""
    direct = THEME.search(text)
    related = direct or (scores[0] >= 0.70 and PART.search(text) and "机器人" in text)
    if not related:
        return 0, "无直接相关描述"
    if AMBIGUOUS.search(text) and not SUBJECT.search(text):
        return 0, "投资或调研语境"
    parts = re.split(r"[，,。；;！？]", text)
    level, reason = 0, "行业或其他背景"
    for i, clause in enumerate(parts):
        if not clause:
            continue
        near = "，".join(parts[max(0, i - 2) : i + 1])
        topic = THEME.search(near)
        if not topic and not (scores[0] >= 0.70 and "机器人" in near):
            continue
        if INDUSTRY.search(clause) or AMBIGUOUS.search(clause):
            continue
        if MARKET.search(clause) and not SUBJECT.search(clause):
            continue
        actor = SUBJECT.search(near) or (REALIZED.search(clause) and PART.search(near))
        if not actor:
            continue
        if re.search(r"不涉及|未开展|未涉足|并无相关业务", clause):
            continue
        if RISK.search(clause) or CAPABILITY.search(clause):
            if not level and PROJECT.search(near) and SUBJECT.search(near):
                level, reason = 1, "规划或能力，未认定兑现"
            continue
        if not (REALIZED.search(near) or (TEST.search(clause) and "客户" in near)):
            if not level and PROJECT.search(near) and SUBJECT.search(near):
                level, reason = 1, "公司项目或技术布局"
            continue
        if not topic:
            if PROJECT.search(near) and not level:
                level, reason = 1, "语义检索补回，终端品类待核"
            continue
        if SALE.search(clause) and not re.search("定点采购协议|仅供测试|样品交付|样机交付", clause):
            return 3, "有生产、订单或供应动作，需核产品"
        if TEST.search(clause) and level < 2:
            level, reason = 2, "客户验证、送样、试点或定点"
        elif not level and PROJECT.search(near):
            level, reason = 1, "项目或产品研发"
    if (
        not level
        and direct
        and scores[3] >= 0.56
        and not MARKET.search(text)
        and not AMBIGUOUS.search(text)
    ):
        if (
            SUBJECT.search(text)
            and PROJECT.search(text)
            and not re.search(r"不涉及|未开展|未涉足", text)
        ):
            return 1, "公司技术方向，未见明确交付"
    return level, reason
