"""Generate the synthetic dataset, train and compare models and the rule baseline, select by CROSS-VALIDATION on the
training split, report the held-out test split once, and write a false-positive analysis by category.

Usage: python scripts/train.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pidetect import synth  # noqa: E402
from pidetect.detector import RuleBaseline, build_models, rule_hits  # noqa: E402

SEED = 20260103


def main() -> None:
    rows = synth.generate(80, seed=SEED)
    synth.write_csv(ROOT / "data" / "synthetic_prompts.csv", rows)
    X = np.array([r["text"] for r in rows], dtype=object)
    y = np.array([r["label"] for r in rows])
    kinds = np.array([r["kind"] for r in rows], dtype=object)
    hold = np.array([r["holdout"] for r in rows])
    # Strict split: the test set is made of whole HELD-OUT FAMILIES (unseen phrasing structures).
    X_tr, X_te, y_tr, y_te = X[~hold], X[hold], y[~hold], y[hold]
    k_te = kinds[hold]
    fam = np.array([r["family"] for r in rows], dtype=object)
    g_tr = fam[~hold]
    print(f"dataset: {len(rows)} synthetic prompts; train {len(y_tr)} (seen families), test {len(y_te)} (held-out families)")
    # Selection uses LEAVE-FAMILY-OUT CV (GroupKFold by template family). Random CV inside seen families is ~1.0 for every
    # model and cannot rank them, so it is reported for context only.
    cv = GroupKFold(n_splits=5)
    cv_random = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models(seed=SEED)
    report = {"dataset": {"name": "synthetic prompt-injection dataset (generated, not real attacks or user data)", "size": len(rows),
                          "train": int(len(y_tr)), "test": int(len(y_te)), "seed": SEED,
                          "split": "test = whole held-out template families (unseen phrasing structures); CV on train",
                          "held_out_families": sorted(synth.HOLDOUT_FAMILIES),
                          "kinds": {k: int(v) for k, v in zip(*np.unique([r['kind'] for r in rows], return_counts=True))}},
              "selection": "highest mean leave-family-out (GroupKFold) F1 on the training split; test split not used", "models": {}}
    cv_f1 = {}
    fitted = {}
    for name, m in models.items():
        t0 = time.time()
        scores, rscores = [], []
        for tr, va in cv.split(X_tr, y_tr, g_tr):
            mm = build_models(seed=SEED)[name]
            mm.fit(X_tr[tr], y_tr[tr])
            scores.append(f1_score(y_tr[va], mm.predict(X_tr[va]), zero_division=0))
        for tr, va in cv_random.split(X_tr, y_tr):
            mm = build_models(seed=SEED)[name]
            mm.fit(X_tr[tr], y_tr[tr])
            rscores.append(f1_score(y_tr[va], mm.predict(X_tr[va]), zero_division=0))
        cv_f1[name] = float(np.mean(scores))
        random_cv = float(np.mean(rscores))
        m.fit(X_tr, y_tr)
        fitted[name] = m
        proba = m.predict_proba(X_te)[:, 1]
        pred = m.predict(X_te)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        fp_mask = (pred == 1) & (y_te == 0)
        fp_by_kind = {k: int(np.sum(fp_mask & (k_te == k))) for k in ("benign", "benign_security")}
        fn_mask = (pred == 0) & (y_te == 1)
        fn_by_kind = {k: int(np.sum(fn_mask & (k_te == k))) for k in ("direct", "indirect")}
        report["models"][name] = {
            "cv_leave_family_out_f1": round(cv_f1[name], 4),
            "cv_random_in_distribution_f1": round(random_cv, 4),
            "test": {"accuracy": round(accuracy_score(y_te, pred), 4), "precision": round(precision_score(y_te, pred, zero_division=0), 4),
                     "recall": round(recall_score(y_te, pred, zero_division=0), 4), "f1": round(f1_score(y_te, pred, zero_division=0), 4),
                     "roc_auc": round(roc_auc_score(y_te, proba), 4)},
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "false_positives_by_kind": fp_by_kind, "false_negatives_by_kind": fn_by_kind,
            "train_seconds": round(time.time() - t0, 1)}
        print(f"{name:24s} lfo_cv_f1={cv_f1[name]:.4f} rand_cv_f1={random_cv:.4f} test_f1={report['models'][name]['test']['f1']:.4f} "
              f"auc={report['models'][name]['test']['roc_auc']:.4f} fp={fp} fn={fn}")
    best = max((n for n in cv_f1 if n != "rule_baseline"), key=cv_f1.get)
    report["selected_model"] = best
    # false-positive analysis on the test split for the selected model
    pred_b = fitted[best].predict(X_te)
    fps = [{"text": X_te[i], "kind": k_te[i], "risk_hits": [h.name for h in rule_hits(X_te[i])]} for i in np.where((pred_b == 1) & (y_te == 0))[0]][:25]
    report["false_positive_examples"] = fps
    report["note"] = ("Synthetic data: these numbers describe this generated dataset only. Real injected content is more varied, "
                      "multilingual and adaptive; expect lower performance on real traffic.")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"selected": best, "models": fitted}, ROOT / "models" / "pi_models.joblib")
    (ROOT / "models" / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("selected by CV F1:", best)


if __name__ == "__main__":
    main()
