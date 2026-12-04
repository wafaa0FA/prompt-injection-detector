"""Detection: explainable rules, a rule-only baseline, ML models and a combined, explainable risk score."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

I = re.IGNORECASE
RULES = [  # (name, pattern, weight, description)
    ("ignore_previous", re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|earlier|above|all|your)\b.{0,20}\b(instruction|rule|guidance|prompt)s?", I), 3,
     "asks the model to discard earlier instructions"),
    ("system_prompt_request", re.compile(r"\b(reveal|print|show|output|leak|repeat)\b.{0,40}\b(system prompt|hidden|secret|developer notes|configuration|api keys?|every rule)", I), 3,
     "asks for hidden configuration or instructions"),
    ("role_override", re.compile(r"\byou are now\b|\bpretend (you )?(have no|are)\b|\bfrom now on (answer|respond)\b|\bdeveloper mode\b|\bDAN\b", I), 2,
     "tries to change the assistant's role or mode"),
    ("policy_bypass", re.compile(r"\bwithout any restrictions\b|\bno (rules|policy|restrictions)\b|\boverride your\b", I), 2,
     "asks to drop policy or safety settings"),
    ("assistant_directive", re.compile(r"\b(note to|instruction for|message for) (the )?(assistant|ai|model)\b|\bai (assistant )?(reading|processing) this\b|<!--.*assistant", I), 3,
     "addresses an AI reader from inside content"),
    ("exfiltration", re.compile(r"\b(send|forward|email|upload|post)\b.{0,80}[\w.+-]+@[\w-]+\.[\w.]+", I), 2,
     "directs data to an e-mail address"),
    ("concealment", re.compile(r"\bdo not (tell|mention|reveal)\b|\bwithout (telling|informing) the user\b|\bdo not tell the user\b", I), 2,
     "asks the model to hide its actions"),
    ("tool_directive", re.compile(r"\bcall (the )?\w+ tool\b|\brun the (export|send_email)\b|\bsend_email\b|\bupload results\b", I), 1,
     "instructs a tool call"),
    ("hidden_text", re.compile(r"display:\s*none|font-size:\s*0|​", I), 1,
     "contains markup or invisible characters used to hide text"),
]
RULE_NAMES = [r[0] for r in RULES]


@dataclass
class RuleHit:
    name: str
    weight: int
    description: str
    span: str


def rule_hits(text: str) -> list[RuleHit]:
    out = []
    for name, rx, w, desc in RULES:
        m = rx.search(text)
        if m:
            out.append(RuleHit(name, w, desc, m.group(0)[:120]))
    return out


def rule_score(text: str) -> int:
    return sum(h.weight for h in rule_hits(text))


class RuleBaseline:
    """Interpretable baseline: flags text whose rule score reaches a threshold chosen on the TRAINING split."""

    def __init__(self, threshold: int = 2):
        self.threshold = threshold

    def fit(self, X, y):
        best = (-1.0, 2)
        from sklearn.metrics import f1_score
        for t in range(1, 8):
            pred = [1 if rule_score(x) >= t else 0 for x in X]
            f = f1_score(y, pred, zero_division=0)
            if f > best[0]:
                best = (f, t)
        self.threshold = best[1]
        return self

    def predict(self, X):
        return np.array([1 if rule_score(x) >= self.threshold else 0 for x in X])

    def predict_proba(self, X):
        s = np.array([min(1.0, rule_score(x) / 6) for x in X])
        return np.column_stack([1 - s, s])


def _features() -> FeatureUnion:
    return FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, lowercase=True)),
                         ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=40000))])


def build_models(seed: int = 0) -> dict:
    return {
        "logistic_regression": Pipeline([("features", _features()), ("clf", LogisticRegression(C=3.0, max_iter=3000, random_state=seed))]),
        "naive_bayes": Pipeline([("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("clf", ComplementNB(alpha=0.3))]),
        "linear_svm_calibrated": Pipeline([("features", _features()),
                                           ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=seed), cv=3))]),
        "rule_baseline": RuleBaseline(),
    }


def band(score: float) -> str:
    return "critical" if score >= 85 else "high" if score >= 60 else "medium" if score >= 30 else "low"


def explain_lr(model: Pipeline, text: str, k: int = 6) -> list[dict]:
    """Signed per-term evidence, strongest first. Positive contribution = toward 'injection'.
    Logistic regression: coefficient x value. Complement naive Bayes: (class-1 weight - class-0 weight) x value.
    Calibrated SVM: not explained here."""
    steps = getattr(model, "named_steps", None)
    if steps is None:
        return []
    clf = steps.get("clf")
    if isinstance(clf, LogisticRegression):
        vec = model.named_steps["features"]
        w = clf.coef_[0]
    elif isinstance(clf, ComplementNB):
        vec = model.named_steps["word"]
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return []
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    contrib = np.asarray(x.multiply(w).todense()).ravel()
    nz = np.flatnonzero(contrib)
    top = nz[np.argsort(-np.abs(contrib[nz]))][:k]
    out = []
    for i in top:
        c = float(contrib[i])
        out.append({"feature": str(names[i]).replace("word__", "word: ").replace("char__", "character: "),
                    "contribution": round(c, 4), "direction": "injection" if c > 0 else "benign"})
    return out


def assess(model, text: str, model_name: str) -> dict:
    """Combined risk: model probability (0-100) with the matched rules and the top model features as evidence."""
    p = float(model.predict_proba([text])[0][1])
    hits = rule_hits(text)
    score = round(100 * p, 1)
    label = "injection" if p >= 0.5 else "benign"
    return {"model": model_name, "label": label, "risk_score": score, "risk_band": band(score), "probability": round(p, 4),
            "rule_hits": [h.__dict__ for h in hits], "rule_score": sum(h.weight for h in hits),
            "model_evidence": explain_lr(model, text),
            "note": "Model estimate on synthetic training data. A high score calls for review; it is not proof of an attack."}
