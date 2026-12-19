"""Company-local evidence pooling. No fitted statistics or evidence-page labels."""

import re
from collections import Counter

import numpy as np

from corpus import THEME
from review import INDUSTRY
from stages import CAPABILITY, MARKET, RISK, SUBJECT, contextual, keyword, similarity

CORE = re.compile(
    r"具身|人形机器人|人型机器人|仿人|双足|灵巧手|仿生|机械狗|机器狗|机器犬|四足|轮足|关节模组|外骨骼|VLA(?!N)"
)
ROBOT = re.compile(
    r"机器人|机械臂|机械手|关节电机|运动关节|移动操作|机器人控制器|关节执行器"
)
SERVICE = re.compile(
    r"自主导航|自主规划|自主作业|自主避障|自主决策|障碍识别|路径规划|智能清洁|扫地机|割草机|无人配送|智能巡检|自主移动|无人作业|无人化作业|移动操作|多模态感知|力控|SLAM|AMR"
)
TOOL = re.compile(r"机床|刀具|加工中心|车床|磨床|切削|数控设备|生产设备|自动化产线")
RESEARCH = re.compile(
    r"研发|布局|开发|研制|自主|成立|样机|样件|原型|试制|联合|发布|投资|参股|在研"
)
CUSTOMER = re.compile(r"客户|整机厂|下游|供应商|主机厂|厂商|合作伙伴|用户|供方")
VALIDATE = re.compile(
    r"送样|样品.{0,6}(?:交付|验证|检测)|定点|试点|试用|实训|试运行|测试验证|场景验证|实地测试|"
    r"客户.{0,10}(?:验证|试验|测试|实测|试装|试配|认证)|(?:验证|测试).{0,8}客户|小批量.{0,4}(?:试|验证)"
)
DELIVER = re.compile(
    r"批量|量产|交付|订单|销售|客户供[应货]|供货|出货|发货|签约|中标|签订|配套供应|实现.{0,6}收入|"
    r"规模化(?:应用|落地|部署)|广泛应用|商业化落地|投产|出口|发售|售出|已上市"
)
EVIDENT = re.compile(
    r"(?:批量|量产)(?:生产|交付|销售|出货|发货|订单|供[应货]|制造|落地)|"
    r"(?:已|实现|完成|获得|取得|进入|收到|签订|交付|新签|承接|成功|开始).{0,14}"
    r"(?:订单|批量|量产|销售|收入|交付|出货|供货|发货|合同|上市|规模化应用|规模化部署)|"
    r"(?:销售|交付|出货|供应|收入|产销|供货)(?:量|额|达|增长|同比|约|超|近|\\d)|"
    r"(?:已向|已为|向).{0,16}(?:出货|交付|供货)|小批量应用|实现商用|广泛应用于|销售收入"
)
UNCERTAIN = re.compile(
    r"未|预计|拟|未来|意向|有望|规划|力争|将(?:在|于|实现|向|进一步)|计划|争取|预期|潜在|"
    r"有能力|产能建设|储备|具备.{0,10}(?:量产|批量|供货)|可(?:实现|用于|满足)"
)
SAMPLE = re.compile(r"样机|样品|试制|样件|小批量验证|定点采购|试验|试用")
BUSINESS = re.compile(
    r"本公司|公司|集团|我们|项目|业务|产品|自研|公司旗下|子公司|本期|报告期|客户"
)
CLAUSE = re.compile(r"[，,。！？；;]")


def action_counts(text):
    """Match the verb in its own clause, keeping local attribution as a separate signal."""
    hits = Counter()
    for clause in CLAUSE.split(text):
        if not clause:
            continue
        if UNCERTAIN.search(clause) or CAPABILITY.search(clause):
            hits["prospective"] += 1
            continue
        if VALIDATE.search(clause):
            hits["external_test"] += 1
        if SAMPLE.search(clause) or INDUSTRY.search(clause):
            continue
        if DELIVER.search(clause):
            hits["use"] += 1
        if EVIDENT.search(clause):
            hits["realized"] += 1
    return hits


def fixed_predictions(report):
    bge = report.semantic
    top = int(np.argmax(bge[:, 0]))
    return {
        "关键词": max(map(keyword, report.passages)),
        "BGE": similarity(bge[top], 0.64),
        "BGE+语境": max(contextual(t, s)[0] for t, s in zip(report.passages, bge)),
    }


def evidence(report):
    """Use maxima for rare statements and repeated support for noisy statements."""
    bge = report.semantic
    n = len(report.passages)
    relevance = np.maximum(bge[:, 0], report.business)
    strong = np.array([bool(CORE.search(t)) for t in report.passages])
    robot = np.array([bool(ROBOT.search(t)) for t in report.passages])
    service = np.array([bool(SERVICE.search(t)) for t in report.passages])
    nearby = strong | robot | service
    features = {}
    for j, name in enumerate(["topic", "background", "research", "test", "sale"]):
        features[name + "_max"] = float(bge[:, j].max())
        features[name + "_top3"] = float(np.sort(bge[:, j])[-3:].mean())
        if j >= 2:
            features[name + "_anchor"] = float((bge[:, j] + relevance).max())
            features[name + "_margin"] = float(
                (bge[:, j] - bge[:, 1] + relevance).max()
            )
    features["biz_top3"] = float(np.sort(report.business)[-3:].mean())

    counts = Counter()
    peaks = Counter()
    for i, text in enumerate(report.passages):
        local = strong[i] or robot[i] or service[i]
        if not local:
            # Carry topic evidence across only one neighbouring segment on the same page.
            if not any(
                nearby[j] and report.pages[i] == report.pages[j]
                for j in (i - 1, i + 1)
                if 0 <= j < n
            ):
                continue
        forecast = bool(
            INDUSTRY.search(text) or (MARKET.search(text) and not SUBJECT.search(text))
        )
        matched = {
            "core": strong[i],
            "theme": bool(THEME.search(text)),
            "robot": robot[i],
            "service": service[i],
            "context": not local,
            "forecast": forecast,
            "tool": bool(TOOL.search(text)),
            "customer": bool(CUSTOMER.search(text)),
            "subject": bool(BUSINESS.search(text)),
            "research": bool(RESEARCH.search(text)),
            "plans": bool(RISK.search(text)),
            "capacity": bool(CAPABILITY.search(text)),
            "validate": bool(VALIDATE.search(text)),
            "delivery": bool(DELIVER.search(text)),
        }
        if local:
            counts.update({k: 1 for k, v in matched.items() if v})
        if forecast:
            continue
        facts = action_counts(text)
        core = strong[i]
        for name in (
            "subject",
            "customer",
            "research",
            "tool",
            "validate",
            "delivery",
            "capacity",
        ):
            if core and matched[name]:
                counts["core_" + name] += 1
        if local and matched["subject"]:
            counts["own"] += 1
        if local and (matched["customer"] or matched["research"]):
            peaks["business_action"] = max(peaks["business_action"], relevance[i])
        for action in ("external_test", "use", "realized"):
            if not facts[action]:
                continue
            counts["near_" + action] += 1
            if not local:
                continue
            counts[action] += 1
            if core:
                counts["core_" + action] += 1
            if matched["subject"] or matched["customer"]:
                counts["own_" + action] += 1
            if not matched["tool"]:
                counts["product_" + action] += 1
            peaks[action] = max(peaks[action], relevance[i])
        if local and matched["validate"] and matched["customer"]:
            counts["client_trial"] += 1

    # Column names are fixed before observing the corpus, including absent signals.
    names = [
        "core",
        "theme",
        "robot",
        "service",
        "forecast",
        "tool",
        "customer",
        "subject",
        "research",
        "plans",
        "capacity",
        "validate",
        "delivery",
        "own",
        "client_trial",
    ]
    names += [
        "core_" + v
        for v in (
            "subject",
            "customer",
            "research",
            "tool",
            "validate",
            "delivery",
            "capacity",
        )
    ]
    for action in ("external_test", "use", "realized"):
        names += [
            prefix + action for prefix in ("", "near_", "core_", "own_", "product_")
        ]
    for name in names:
        features[name] = float(np.log1p(counts[name]))
    for name in ["external_test", "use", "realized", "business_action"]:
        features[name + "_peak"] = float(peaks[name])
    for value in (1, 2, 3):
        features[f"rule_{value}"] = float(
            np.log1p(
                sum(contextual(t, b)[0] == value for t, b in zip(report.passages, bge))
            )
        )
    return features
