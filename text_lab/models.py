"""Nested company-level comparison. Inner selection never receives outer test data."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retrieve import TEXTS, grouped, lexical_vectorizer
from stages import similarity

SEED = 20261219
N_OUTER = 5
N_INNER = 4
KINDS = ("逻辑回归", "极端随机树", "等权融合")
W2 = (0.75, 1.0, 1.4, 2.0, 2.8)
W3 = (0.75, 1.0, 1.4, 2.0, 2.8, 4.0)


def splits(y, n, seed):
    if not np.array_equal(np.unique(y), np.arange(4)) or np.bincount(y).min() < n:
        raise ValueError("四阶段样本量不足以分层")
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y))


def tfidf_baseline(train, test):
    """Fit the original vocabulary and IDF inside the outer training set."""
    vectorizer = lexical_vectorizer()
    vectorizer.fit(t for report in train for t in report.passages)
    anchors = vectorizer.transform(TEXTS).T
    predictions = []
    for report in test:
        scores = grouped((vectorizer.transform(report.passages) @ anchors).toarray())
        predictions.append(similarity(scores[np.argmax(scores[:, 0])], 0.09))
    return predictions


def probabilities(x, y, out, seed):
    linear = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.08, class_weight="balanced", max_iter=2500, random_state=seed
        ),
    )
    trees = ExtraTreesClassifier(
        n_estimators=350,
        min_samples_leaf=2,
        max_features=0.45,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    a = linear.fit(x, y).predict_proba(out)
    b = trees.fit(x, y).predict_proba(out)
    return np.stack([a, b, (a + b) / 2], axis=1)


def metrics(y, pred):
    cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
    diag, support, positives = cm.diagonal(), cm.sum(axis=1), cm.sum(axis=0)
    macro = (2 * diag / np.maximum(1, support + positives)).mean()
    return {
        "准确率": float(diag.sum() / cm.sum()),
        "宏F1": float(macro),
        "阶段3召回率": float(diag[3] / max(1, support[3])),
        "阶段3精确率": float(diag[3] / max(1, positives[3])),
        "交付判对": int(diag[3]),
        "误报": int(positives[3] - diag[3]),
        "漏报": int(support[3] - diag[3]),
    }


@dataclass(frozen=True)
class Choice:
    kind: int
    w2: float
    w3: float

    def predict(self, values):
        weights = np.array([1, 1, self.w2, self.w3])
        return np.argmax(values[:, self.kind, :] * weights, axis=1)


def choose(y, inner):
    ranked = []
    for i, w2, w3 in product(range(len(KINDS)), W2, W3):
        choice = Choice(i, w2, w3)
        scores = metrics(y, choice.predict(inner))
        recall, precision = scores["阶段3召回率"], scores["阶段3精确率"]
        passes = recall >= 0.60 and precision >= 0.45
        priority = (
            passes,
            scores["宏F1"],
            recall,
            precision,
            -abs(w2 - 1) - abs(w3 - 1),
        )
        ranked.append((priority, choice))
    priority, choice = max(ranked, key=lambda item: item[0])
    return choice, bool(priority[0])


def fit_fold(x, y, out, seed):
    """x and y contain only outer training companies. out is label-free."""
    inner = np.full((len(y), len(KINDS), 4), np.nan)
    for fold, (train, valid) in enumerate(splits(y, N_INNER, seed)):
        inner[valid] = probabilities(x[train], y[train], x[valid], seed + fold + 1)
    if not np.isfinite(inner).all():
        raise ValueError("内层折外预测不完整")
    choice, passes = choose(y, inner)
    probabilities_out = probabilities(x, y, out, seed)
    pred = {
        kind: Choice(i, 1, 1).predict(probabilities_out) for i, kind in enumerate(KINDS)
    }
    pred["内层选模"] = choice.predict(probabilities_out)
    log = dict(
        学习器=KINDS[choice.kind],
        验证权重=choice.w2,
        交付权重=choice.w3,
        内层达标="是" if passes else "否，回退宏F1",
    )
    return pred, log
