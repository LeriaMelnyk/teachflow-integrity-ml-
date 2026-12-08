from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score

from . import anomaly, collusion, similarity
from .features import build_features, select
from .synthetic import CohortConfig as SynConfig, generate_cohort

ENSEMBLE = "Ансамбль (z-score + IF)"


def synthetic_factory(seed, **kw):
    allowed = set(SynConfig.__dataclass_fields__)
    return generate_cohort(SynConfig(seed=seed, **{k: v for k, v in kw.items() if k in allowed}))


def precision_at_k(y, s, k_share=0.10):
    k = max(1, int(round(k_share * len(y))))
    return float(np.asarray(y)[np.argsort(-s)[:k]].mean())


def _xy(coh, feature_set):
    X = select(build_features(coh.answers), feature_set)
    meta = coh.attempts.set_index("attempt_id").loc[X.index]
    return X, meta, meta["is_cheater"].to_numpy()


def eval_anomaly(make=synthetic_factory, seeds=range(10), cfg_kwargs=None, k_share=0.10,
                 feature_set="all", detectors=None):
    cfg_kwargs = cfg_kwargs or {}
    detectors = detectors or anomaly.DETECTORS
    rows, per_type = [], []
    for seed in seeds:
        coh = make(seed, **cfg_kwargs)
        X, meta, y = _xy(coh, feature_set)
        k = max(1, int(round(k_share * len(y))))
        for name, fn in detectors.items():
            s = fn(X, seed=seed)
            rows.append({"seed": seed, "detector": name, "ROC-AUC": roc_auc_score(y, s),
                         "PR-AUC": average_precision_score(y, s),
                         f"Precision@{int(k_share * 100)}%": precision_at_k(y, s, k_share)})
            top = set(X.index[np.argsort(-s)[:k]])
            for role in ["lookup", "leaked_key", "colluder"]:
                ids = meta.index[meta.role == role]
                if len(ids):
                    per_type.append({"seed": seed, "detector": name, "type": role,
                                     "value": np.mean([i in top for i in ids])})
            fp = meta.loc[[i for i in top if not meta.loc[i, "is_cheater"]], "honest_kind"]
            for kind in ["normal", "distractible", "fast_strong"]:
                per_type.append({"seed": seed, "detector": name, "type": f"FP:{kind}",
                                 "value": float((fp == kind).sum())})
    return pd.DataFrame(rows), pd.DataFrame(per_type)


def type_table(per_type: pd.DataFrame) -> pd.DataFrame:
    tt = per_type.groupby(["detector", "type"]).value.mean().unstack()
    order = ["lookup", "leaked_key", "colluder", "FP:normal", "FP:distractible", "FP:fast_strong"]
    return tt[[c for c in order if c in tt]]


def intensity_sweep(make, intensities=(0.25, 0.5, 0.75, 1.0), seeds=range(5), feature_set="all"):
    out = []
    for it in intensities:
        r, _ = eval_anomaly(make, seeds, {"cheat_intensity": it}, feature_set=feature_set)
        out.append(r.assign(intensity=it))
    return pd.concat(out, ignore_index=True)


def ablation(make, seeds=range(5), feature_set="all", metric="PR-AUC"):
    rows = []
    for seed in seeds:
        coh = make(seed)
        X, _, y = _xy(coh, feature_set)
        base = average_precision_score(y, anomaly.ensemble_score(X, seed))
        rows.append({"seed": seed, "feature": "(усі ознаки)", metric: base, "drop": 0.0})
        for f in X.columns:
            v = average_precision_score(y, anomaly.ensemble_score(X.drop(columns=f), seed))
            rows.append({"seed": seed, "feature": f, metric: v, "drop": base - v})
    return pd.DataFrame(rows)


def cohort_size_sweep(make, sizes=(50, 100, 200, 300, 500), seeds=range(5), feature_set="all"):
    out = []
    for n in sizes:
        r, _ = eval_anomaly(make, seeds, {"n_students": n}, feature_set=feature_set,
                            detectors={k: anomaly.DETECTORS[k] for k in
                                       ["Правила (бейзлайн)", "Robust z-score", "Isolation Forest", ENSEMBLE]})
        out.append(r.assign(n_students=n))
    return pd.concat(out, ignore_index=True)


def fp_profile(make, seeds=range(10), k_share=0.10, feature_set="all"):
    rows = []
    for seed in seeds:
        coh = make(seed)
        X, meta, _ = _xy(coh, feature_set)
        s = anomaly.ensemble_score(X, seed)
        k = max(1, int(round(k_share * len(s))))
        top = set(X.index[np.argsort(-s)[:k]])
        ans = coh.answers.groupby("attempt_id").agg(
            accuracy=("is_correct", "mean"), median_time_s=("time_ms", lambda t: t.median() / 1000),
            **({"change_rate": ("n_changes", lambda c: (c > 0).mean())} if "n_changes" in coh.answers else {}))
        honest = meta.index[~meta.is_cheater]
        for a in honest:
            r = {"seed": seed, "flagged": a in top, **ans.loc[a].to_dict()}
            if "platform" in meta:
                r["mobile"] = float(meta.loc[a, "platform"] == "mobile")
            rows.append(r)
    df = pd.DataFrame(rows)
    summary = df.groupby("flagged").mean(numeric_only=True).drop(columns="seed").T
    summary.columns = ["не позначені" if not c else "помилково позначені" for c in summary.columns]
    counts = df.groupby("seed").flagged.sum().mean()
    return summary, counts, df


def flagged_explanations(coh, feature_set="all", k_share=0.10, honest_only=True, top=8):
    X, meta, _ = _xy(coh, feature_set)
    s = anomaly.ensemble_score(X)
    k = max(1, int(round(k_share * len(s))))
    out = []
    for a in X.index[np.argsort(-s)[:k]]:
        if honest_only and meta.loc[a, "is_cheater"]:
            continue
        out.append((a, meta.loc[a, "role"], anomaly.explain(X, a)))
    return out[:top]


def true_pairs(attempts: pd.DataFrame):
    pairs = set()
    for _, sub in attempts[attempts.group_id >= 0].groupby("group_id"):
        pairs.update(itertools.combinations(sorted(sub.student_id), 2))
    return pairs


def pred_pairs(groups):
    pairs = set()
    for g in groups:
        pairs.update(itertools.combinations(sorted(g), 2))
    return pairs


def pair_prf(tp_set, pred_set):
    tp = len(tp_set & pred_set)
    p = tp / len(pred_set) if pred_set else 0.0
    r = tp / len(tp_set) if tp_set else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


SIM_VARIANTS = {
    "Jaccard": dict(weighted=False, min_shared=1),
    "IDF-Jaccard": dict(weighted=True, min_shared=1),
    "IDF-Jaccard + ≥2 спільні помилки": dict(weighted=True, min_shared=2),
}
BEST_VARIANT = "IDF-Jaccard + ≥2 спільні помилки"


def part2_questions(coh):
    q = coh.questions
    return set(q.loc[q["part"] == 2, "question_id"]) if "part" in q else set()


def eval_collusion_once(coh, method="DBSCAN", variant=BEST_VARIANT, param=0.55,
                        exclude_part2=True, _cache=None):
    key = (id(coh), variant, exclude_part2)
    if _cache is not None and key in _cache:
        ids, D = _cache[key]
    else:
        sets = collusion.wrong_answer_sets(coh.answers, part2_questions(coh) if exclude_part2 else None)
        ids, D = collusion.distance_matrix(sets, **SIM_VARIANTS[variant])
        if _cache is not None:
            _cache[key] = (ids, D)
    if method == "DBSCAN":
        labels = collusion.cluster_dbscan(D, eps=param)
    elif method == "Agglomerative":
        labels = collusion.cluster_agglomerative(D, threshold=param)
    else:
        labels = collusion.cluster_pairwise(D, threshold=param)
    groups = collusion.groups_from_labels(ids, labels)
    p, r, f = pair_prf(true_pairs(coh.attempts), pred_pairs(groups))
    truth = coh.attempts.set_index("student_id").loc[ids, "group_id"].to_numpy()
    t_lab = np.where(truth >= 0, truth, -np.arange(1, len(truth) + 1) - 1000)
    p_lab = np.where(labels >= 0, labels, -np.arange(1, len(labels) + 1) - 1000)
    return {"precision": p, "recall": r, "F1": f, "ARI": adjusted_rand_score(t_lab, p_lab),
            "n_groups": len(groups)}


def eval_collusion(make=synthetic_factory, seeds=range(5), params=np.round(np.arange(0.3, 0.96, 0.05), 2),
                   cfg_kwargs=None, exclude_part2=True,
                   methods=("DBSCAN", "Agglomerative", "Pairwise threshold"), variants=None):
    cfg_kwargs = cfg_kwargs or {}
    variants = variants or list(SIM_VARIANTS)
    rows = []
    for seed in seeds:
        coh = make(seed, **cfg_kwargs)
        cache = {}
        for method in methods:
            for variant in variants:
                for prm in params:
                    r = eval_collusion_once(coh, method, variant, prm, exclude_part2, _cache=cache)
                    rows.append({"seed": seed, "method": method, "similarity": variant,
                                 "param": prm, **r})
    return pd.DataFrame(rows)


def choose_eps(col: pd.DataFrame, min_precision=0.9):
    d = (col[(col.method == "DBSCAN") & (col.similarity == BEST_VARIANT)]
         .groupby("param")[["precision", "recall", "F1"]].mean())
    ok = d[d.precision >= min_precision]
    if len(ok):
        return float(ok.recall.idxmax()), d, "precision ≥ %.1f" % min_precision
    return float(d.F1.idxmax()), d, "precision ≥ %.1f недосяжна → максимальний F1" % min_precision


def _methods(methods=None):
    if methods is not None:
        return methods
    return {k: v for k, v in similarity.METHODS.items()
            if "Ембедінги" not in k or similarity.embeddings_available()}


def _hybrid(T: pd.DataFrame, names, group_col):
    preds = np.zeros(len(T))
    for g in T[group_col].unique():
        tr, te = (T[group_col] != g).to_numpy(), (T[group_col] == g).to_numpy()
        if T.loc[tr, "y"].nunique() < 2:
            continue
        lr = LogisticRegression(max_iter=1000).fit(T.loc[tr, names], T.loc[tr, "y"])
        preds[te] = lr.predict_proba(T.loc[te, names])[:, 1]
    return preds


def scientsbank_eval(pairs_by_q, methods=None, hybrid_groups=5):
    methods = _methods(methods)
    recs = []
    for qid, item in pairs_by_q.items():
        texts = item["texts"]
        mats = {name: fn(texts) for name, fn in methods.items()}
        for (i, j, level) in item["pairs"]:
            r = {"question": qid, "level": level, "y": int(level != "non")}
            for name, S in mats.items():
                r[name] = float(S[i, j])
            recs.append(r)
    P = pd.DataFrame(recs)
    names = list(methods)
    if len(names) > 1:
        qs = P.question.unique()
        fold = {q: k % hybrid_groups for k, q in enumerate(np.random.default_rng(0).permutation(qs))}
        P["fold"] = P.question.map(fold)
        P["Гібрид (LogReg)"] = _hybrid(P, names, "fold")
        names = names + ["Гібрид (LogReg)"]
    rows = []
    for name in names:
        r = {"method": name, "ROC-AUC (усі)": roc_auc_score(P.y, P[name]),
             "PR-AUC (усі)": average_precision_score(P.y, P[name])}
        neg = P[P.level == "non"]
        for lvl in ["cut", "light", "heavy"]:
            pos = P[P.level == lvl]
            if len(pos):
                yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                r[f"ROC-AUC {lvl}"] = roc_auc_score(yy, np.r_[pos[name], neg[name]])
        rows.append(r)
    return pd.DataFrame(rows), P


def clough_eval(df: pd.DataFrame, methods=None):
    methods = _methods(methods)
    cat_rows, feats_a, feats_b = [], {}, {}
    for task, sub in df.groupby("task"):
        sub = sub.reset_index(drop=True)
        oi = sub.index[sub.category == "orig"]
        if len(oi) == 0:
            continue
        oi = oi[0]
        stud = sub.index[sub.category != "orig"]
        for name, fn in methods.items():
            S = fn(sub["text"].tolist())
            for i in stud:
                feats_a.setdefault((task, i), {"y": sub.category[i] != "non",
                                               "category": sub.category[i], "task": task})[name] = S[i, oi]
            for i, j in itertools.combinations(stud, 2):
                feats_b.setdefault((task, i, j), {"y": (sub.category[i] != "non") and (sub.category[j] != "non"),
                                                  "task": task})[name] = S[i, j]
    A, B = pd.DataFrame(feats_a.values()), pd.DataFrame(feats_b.values())
    names = list(methods)
    rows = []
    for name in names:
        rows.append({"method": name, "A: ROC-AUC (відповідь vs джерело)": roc_auc_score(A.y, A[name]),
                     "B: ROC-AUC (студент vs студент)": roc_auc_score(B.y, B[name]),
                     "B: PR-AUC": average_precision_score(B.y, B[name])})
        for cat, g in A.groupby("category"):
            cat_rows.append({"method": name, "category": cat, "mean_sim": g[name].mean()})
    if len(names) > 1:
        A["Гібрид (LogReg)"] = _hybrid(A, names, "task")
        B["Гібрид (LogReg)"] = _hybrid(B, names, "task")
        rows.append({"method": "Гібрид (LogReg)",
                     "A: ROC-AUC (відповідь vs джерело)": roc_auc_score(A.y, A["Гібрид (LogReg)"]),
                     "B: ROC-AUC (студент vs студент)": roc_auc_score(B.y, B["Гібрид (LogReg)"]),
                     "B: PR-AUC": average_precision_score(B.y, B["Гібрид (LogReg)"])})
    return pd.DataFrame(rows), pd.DataFrame(cat_rows), A, B
