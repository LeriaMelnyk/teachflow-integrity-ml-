from __future__ import annotations

import datetime as dt
import itertools
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from . import anomaly, cohort, collusion, evaluation as ev
from .features import build_features, select

NOISY = ["guttman_errors", "change_rate", "max_time_ratio"]


class Journal:
    def __init__(self):
        self.rows = []

    def add(self, stage, data, model, params, metric, value, std=np.nan, seconds=np.nan, note=""):
        self.rows.append({"id": len(self.rows) + 1, "дата": dt.date.today().isoformat(), "етап": stage,
                          "дані": data, "модель": model, "параметри": params, "метрика": metric,
                          "значення": round(float(value), 4), "std": round(float(std), 4) if std == std else np.nan,
                          "час, с": round(float(seconds), 2) if seconds == seconds else np.nan, "висновок": note})

    def df(self):
        return pd.DataFrame(self.rows)


def split_students(pool: pd.DataFrame, test_share=0.4, seed=2026):
    ids = np.sort(pool.student_id_raw.unique())
    rng = np.random.default_rng(seed)
    test_ids = set(rng.choice(ids, int(round(test_share * len(ids))), replace=False))
    is_test = pool.student_id_raw.isin(test_ids)
    return pool[~is_test].copy(), pool[is_test].copy()


def maker(pool, qinfo, n_students):
    return lambda seed, **kw: cohort.make_cohort(
        pool, qinfo, cohort.CohortConfig(seed=seed, **{"n_students": n_students, **kw}))


def split_questions(keys, test_share=0.4, seed=2026):
    keys = sorted(keys)
    rng = np.random.default_rng(seed)
    test = set(rng.choice(keys, int(round(test_share * len(keys))), replace=False))
    return [k for k in keys if k not in test], [k for k in keys if k in test]


def _scale(X):
    return RobustScaler().fit_transform(X.to_numpy(dtype=float))


def iforest(X, seed=0, n_estimators=300, max_samples="auto", max_features=1.0):
    m = IsolationForest(n_estimators=n_estimators, max_samples=max_samples, max_features=max_features,
                        contamination="auto", random_state=seed)
    Z = _scale(X)
    return -m.fit(Z).score_samples(Z)


def lof(X, k=20):
    m = LocalOutlierFactor(n_neighbors=min(k, len(X) - 1)).fit(_scale(X))
    return -m.negative_outlier_factor_


def rank01(s):
    r = pd.Series(s).rank(method="average").to_numpy()
    return (r - 1) / max(len(r) - 1, 1)


def ensemble(X, seed=0, w=0.5, if_params=None):
    return w * rank01(anomaly.zscore_score(X)) + (1 - w) * rank01(iforest(X, seed, **(if_params or {})))


def detectors(params):
    ip, k, w = params["if"], params["lof_k"], params["w"]
    return {
        "Dummy (випадковий)": lambda X, seed=0: np.random.default_rng(seed + 7919).random(len(X)),
        "Правила (без ML)": lambda X, seed=0: anomaly.rules_score(X),
        "Robust z-score": lambda X, seed=0: anomaly.zscore_score(X),
        "Isolation Forest": lambda X, seed=0: iforest(X, seed, **ip),
        "LOF": lambda X, seed=0: lof(X, k),
        "Автоенкодер": lambda X, seed=0: anomaly.autoencoder_score(X, seed),
        "Ансамбль (z-score + IF)": lambda X, seed=0: ensemble(X, seed, w, ip),
    }


def _prepare(make, seeds, feature_set, drop=()):
    out = []
    for s in seeds:
        coh = make(s)
        X = select(build_features(coh.answers), feature_set).drop(columns=[c for c in drop], errors="ignore")
        meta = coh.attempts.set_index("attempt_id").loc[X.index]
        out.append((s, X, meta, meta.is_cheater.to_numpy()))
    return out


def _cv(data, fn):
    vals = [average_precision_score(y, fn(X, s)) for s, X, _, y in data]
    return float(np.mean(vals)), float(np.std(vals))


def tune_anomaly(make_dev, seeds, feature_set, journal: Journal):
    tag = f"EdNet dev, ознаки: {feature_set}"
    data = _prepare(make_dev, seeds, feature_set)
    grid_if = [dict(n_estimators=n, max_samples=ms, max_features=mf)
               for n in (100, 300) for ms in ("auto", 0.5) for mf in (0.5, 1.0)]
    res_if = []
    for p in grid_if:
        t0 = time.time()
        m, sd = _cv(data, lambda X, s: iforest(X, s, **p))
        journal.add("підбір", tag, "Isolation Forest", str(p), "PR-AUC", m, sd, time.time() - t0)
        res_if.append((m, p))
    best_if = max(res_if, key=lambda r: r[0])[1]

    res_lof = []
    for k in (10, 20, 35, 50):
        t0 = time.time()
        m, sd = _cv(data, lambda X, s: lof(X, k))
        journal.add("підбір", tag, "LOF", f"n_neighbors={k}", "PR-AUC", m, sd, time.time() - t0)
        res_lof.append((m, k))
    best_k = max(res_lof, key=lambda r: r[0])[1]

    res_w = []
    for w in (0.3, 0.5, 0.7):
        t0 = time.time()
        m, sd = _cv(data, lambda X, s: ensemble(X, s, w, best_if))
        journal.add("підбір", tag, "Ансамбль", f"w(z-score)={w}", "PR-AUC", m, sd, time.time() - t0)
        res_w.append((m, w))
    best_w = max(res_w, key=lambda r: r[0])[1]

    data_drop = _prepare(make_dev, seeds, feature_set, drop=NOISY)
    m_full, sd_full = _cv(data, lambda X, s: ensemble(X, s, best_w, best_if))
    m_drop, sd_drop = _cv(data_drop, lambda X, s: ensemble(X, s, best_w, best_if))
    journal.add("підбір", tag, "Ансамбль", "усі ознаки", "PR-AUC", m_full, sd_full)
    journal.add("підбір", tag, "Ансамбль", "без " + ", ".join(NOISY), "PR-AUC", m_drop, sd_drop,
                note="вилучення кращe" if m_drop > m_full else "вилучення не допомагає")
    drop = NOISY if m_drop > m_full + 0.005 else []

    tables = {"if": pd.DataFrame([{**p, "PR-AUC": m} for m, p in res_if]),
              "lof": pd.DataFrame([{"n_neighbors": k, "PR-AUC": m} for m, k in res_lof]),
              "w": pd.DataFrame([{"w": w, "PR-AUC": m} for m, w in res_w]),
              "drop": pd.DataFrame([{"ознаки": "усі", "PR-AUC": m_full, "std": sd_full},
                                    {"ознаки": "без шумних", "PR-AUC": m_drop, "std": sd_drop}])}
    return {"if": best_if, "lof_k": best_k, "w": best_w, "drop": drop}, tables


def _boot_auc(y, s, n_boot, rng, fn):
    vals = []
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def _boot_mean(x, n_boot, rng):
    x = np.asarray(x, dtype=float)
    vals = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return np.percentile(vals, [2.5, 97.5])


def test_anomaly(make_test, seeds, feature_set, params, k_share=0.10, n_boot=1000, journal=None):
    rng = np.random.default_rng(0)
    data = _prepare(make_test, seeds, feature_set, drop=params["drop"])
    dets = detectors(params)
    pooled = {n: [] for n in dets}
    ys, per_cohort, per_type = [], {n: [] for n in dets}, []
    for s, X, meta, y in data:
        ys.append(y)
        k = max(1, int(round(k_share * len(y))))
        for name, fn in dets.items():
            sc = fn(X, s)
            pooled[name].append(rank01(sc))
            top = np.argsort(-sc)[:k]
            per_cohort[name].append(y[top].mean())
            topset = set(X.index[top])
            for role in ("lookup", "leaked_key", "colluder"):
                ids = meta.index[meta.role == role]
                if len(ids):
                    per_type.append({"seed": s, "detector": name, "type": role,
                                     "value": np.mean([i in topset for i in ids])})
            fp = meta.loc[[i for i in topset if not meta.loc[i, "is_cheater"]], "honest_kind"]
            for kind in ("normal", "distractible", "fast_strong"):
                per_type.append({"seed": s, "detector": name, "type": f"FP:{kind}", "value": float((fp == kind).sum())})
    y_all = np.concatenate(ys)
    rows, curves = [], {}
    for name in dets:
        s_all = np.concatenate(pooled[name])
        pr = average_precision_score(y_all, s_all)
        roc = roc_auc_score(y_all, s_all)
        pr_lo, pr_hi = _boot_auc(y_all, s_all, n_boot, rng, average_precision_score)
        p10 = float(np.mean(per_cohort[name]))
        p_lo, p_hi = _boot_mean(per_cohort[name], n_boot, rng)
        rows.append({"Модель": name, "PR-AUC": pr, "PR-AUC 2,5%": pr_lo, "PR-AUC 97,5%": pr_hi,
                     "ROC-AUC": roc, "Precision@10%": p10, "P@10% 2,5%": p_lo, "P@10% 97,5%": p_hi})
        curves[name] = precision_recall_curve(y_all, s_all)[:2]
        if journal is not None:
            journal.add("тест", f"EdNet test, ознаки: {feature_set}", name, "фінальні параметри", "PR-AUC", pr,
                        note=f"95% ДІ [{pr_lo:.3f}; {pr_hi:.3f}]")
    tt = ev.type_table(pd.DataFrame(per_type))
    return pd.DataFrame(rows), tt, {"y": y_all, "curves": curves, "base_rate": float(y_all.mean())}


def ablation_dev(make_dev, seeds, feature_set, params):
    data = _prepare(make_dev, seeds, feature_set, drop=params["drop"])
    base, _ = _cv(data, lambda X, s: ensemble(X, s, params["w"], params["if"]))
    rows = []
    for f in data[0][1].columns:
        m, sd = _cv([(s, X.drop(columns=f), meta, y) for s, X, meta, y in data],
                    lambda X, s: ensemble(X, s, params["w"], params["if"]))
        rows.append({"ознака": f, "ΔPR-AUC": base - m, "std": sd})
    return pd.DataFrame(rows).sort_values("ΔPR-AUC", ascending=False), base


def rule_groups(sets, k):
    ids = list(sets)
    n = len(ids)
    A = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if len(sets[ids[i]] & sets[ids[j]]) >= k:
                A[i, j] = A[j, i] = 1
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    return collusion.groups_from_labels(ids, np.where(sizes[lab] > 1, lab, -1))


def _coll_metrics(coh, groups):
    p, r, f = ev.pair_prf(ev.true_pairs(coh.attempts), ev.pred_pairs(groups))
    return {"precision": p, "recall": r, "F1": f}


def _pick(df, param, min_precision=0.9):
    d = df.groupby(param)[["precision", "recall", "F1"]].mean()
    ok = d[d.precision >= min_precision]
    return (ok.recall.idxmax() if len(ok) else d.F1.idxmax()), d


def tune_collusion(make_dev, seeds, journal: Journal):
    rows, rule_rows = [], []
    for s in seeds:
        coh = make_dev(s)
        sets = collusion.wrong_answer_sets(coh.answers)
        for variant, kw in ev.SIM_VARIANTS.items():
            ids, D = collusion.distance_matrix(sets, **kw)
            for eps in np.round(np.arange(0.25, 0.71, 0.05), 2):
                g = collusion.groups_from_labels(ids, collusion.cluster_dbscan(D, eps=eps))
                rows.append({"seed": s, "similarity": variant, "eps": eps, **_coll_metrics(coh, g)})
        for k in range(2, 16):
            rule_rows.append({"seed": s, "k": k, **_coll_metrics(coh, rule_groups(sets, k))})
    D_ = pd.DataFrame(rows)
    best = {}
    for variant, g in D_.groupby("similarity"):
        eps, d = _pick(g, "eps")
        best[variant] = (float(eps), d.loc[eps].to_dict(), d)
        journal.add("підбір", "EdNet dev", f"DBSCAN, {variant}", f"eps={eps}", "F1", d.loc[eps, "F1"],
                    note=f"precision {d.loc[eps, 'precision']:.2f}, recall {d.loc[eps, 'recall']:.2f}")
    R = pd.DataFrame(rule_rows)
    k_best, dk = _pick(R, "k")
    journal.add("підбір", "EdNet dev", "Правило: ≥k спільних помилок", f"k={k_best}", "F1", dk.loc[k_best, "F1"],
                note=f"precision {dk.loc[k_best, 'precision']:.2f}, recall {dk.loc[k_best, 'recall']:.2f}")
    cand = {v: b for v, b in best.items() if b[1]["precision"] >= 0.9} or best
    final_variant = max(cand, key=lambda v: (cand[v][1]["recall"], cand[v][1]["F1"]))
    return {"variant": final_variant, "eps": best[final_variant][0], "rule_k": int(k_best),
            "per_variant": {v: b[0] for v, b in best.items()}}, D_, R


def test_collusion(make_test, seeds, cfg, n_boot=1000, journal=None):
    rng = np.random.default_rng(1)
    per = {}
    for s in seeds:
        coh = make_test(s)
        sets = collusion.wrong_answer_sets(coh.answers)
        per.setdefault("Правило (≥k спільних помилок, без ML)", []).append(
            _coll_metrics(coh, rule_groups(sets, cfg["rule_k"])))
        for variant, eps in cfg["per_variant"].items():
            ids, D = collusion.distance_matrix(sets, **ev.SIM_VARIANTS[variant])
            g = collusion.groups_from_labels(ids, collusion.cluster_dbscan(D, eps=eps))
            per.setdefault(f"DBSCAN, {variant}", []).append(_coll_metrics(coh, g))
    rows = []
    for name, ms in per.items():
        r = {"Модель": name}
        for m in ("precision", "recall", "F1"):
            vals = [x[m] for x in ms]
            lo, hi = _boot_mean(vals, n_boot, rng)
            r[m], r[f"{m} 2,5%"], r[f"{m} 97,5%"] = float(np.mean(vals)), lo, hi
        rows.append(r)
        if journal is not None:
            journal.add("тест", "EdNet test", name, "параметри з dev", "F1", r["F1"],
                        note=f"95% ДІ [{r['F1 2,5%']:.3f}; {r['F1 97,5%']:.3f}]")
    return pd.DataFrame(rows)


def collusion_strength(make_test, seeds, cfg, intensities=(0.4, 0.6, 0.8, 1.0)):
    rows = []
    eps, variant = cfg["eps"], cfg["variant"]
    for it in intensities:
        for s in seeds:
            coh = make_test(s, cheat_intensity=it)
            sets = collusion.wrong_answer_sets(coh.answers)
            ids, D = collusion.distance_matrix(sets, **ev.SIM_VARIANTS[variant])
            g = collusion.groups_from_labels(ids, collusion.cluster_dbscan(D, eps=eps))
            rows.append({"частка скопійованих відповідей": round(0.8 * it, 2), "seed": s, **_coll_metrics(coh, g)})
    return pd.DataFrame(rows).groupby("частка скопійованих відповідей")[["precision", "recall", "F1"]].mean()


def _norm(t):
    return re.sub(r"[^\w\s]", "", t.lower()).split()


def exact_rule_matrix(texts):
    n = [" ".join(_norm(t)) for t in texts]
    return np.array([[float(a == b) for b in n] for a in n])


def score_pairs(pairs_by_q, methods):
    recs = []
    rng = np.random.default_rng(3)
    for qid, item in pairs_by_q.items():
        mats = {name: fn(item["texts"]) for name, fn in methods.items()}
        for i, j, level in item["pairs"]:
            r = {"question": qid, "level": level, "y": int(level != "non"),
                 "Dummy (випадковий)": rng.random()}
            for name, S in mats.items():
                r[name] = float(S[i, j])
            recs.append(r)
    return pd.DataFrame(recs)


def threshold_at_precision(y, s, min_precision=0.9):
    p, r, t = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= min_precision)[0]
    if not len(ok):
        return np.nan, np.nan, 0.0
    i = ok[np.argmax(r[ok])]
    return float(t[i]), float(p[i]), float(r[i])


def _cluster_boot_pr(df, col, n_boot, rng):
    qs = df.question.unique()
    groups = {q: g for q, g in df.groupby("question")}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(qs, len(qs), replace=True)
        b = pd.concat([groups[q] for q in pick])
        if b.y.nunique() == 2:
            vals.append(average_precision_score(b.y, b[col]))
    return np.percentile(vals, [2.5, 97.5])


def text_dev_test(P, method_names, dev_q, test_q, n_boot=500, journal=None):
    rng = np.random.default_rng(2)
    dev, test = P[P.question.isin(dev_q)].copy(), P[P.question.isin(test_q)].copy()
    feats = [m for m in method_names if m not in ("Dummy (випадковий)", "Точний збіг (правило, без ML)")]
    lr = LogisticRegression(max_iter=1000).fit(dev[feats], dev.y)
    dev["Гібрид (LogReg)"] = lr.predict_proba(dev[feats])[:, 1]
    test["Гібрид (LogReg)"] = lr.predict_proba(test[feats])[:, 1]
    rows = []
    order = ["Dummy (випадковий)"] + [m for m in method_names if m != "Dummy (випадковий)"] + ["Гібрид (LogReg)"]
    for m in order:
        thr, p_dev, r_dev = threshold_at_precision(dev.y, dev[m])
        pr = average_precision_score(test.y, test[m])
        lo, hi = _cluster_boot_pr(test, m, n_boot, rng)
        pred = test[m] >= thr if thr == thr else np.zeros(len(test), bool)
        tp = int((pred & (test.y == 1)).sum())
        prec = tp / pred.sum() if pred.sum() else np.nan
        rec = tp / (test.y == 1).sum()
        r = {"Метод": m, "PR-AUC (dev)": average_precision_score(dev.y, dev[m]), "PR-AUC (test)": pr,
             "2,5%": lo, "97,5%": hi, "поріг (dev)": thr, "precision (test)": prec, "recall (test)": rec}
        neg = test[test.level == "non"]
        for lvl in ("cut", "light", "heavy"):
            pos = test[test.level == lvl]
            yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            r[f"ROC-AUC {lvl}"] = roc_auc_score(yy, np.r_[pos[m], neg[m]])
        rows.append(r)
        if journal is not None:
            journal.add("тест", "SciEntsBank test", m, f"поріг={thr:.3f}" if thr == thr else "поріг недосяжний",
                        "PR-AUC", pr, note=f"95% ДІ [{lo:.3f}; {hi:.3f}]; P={prec:.2f}, R={rec:.2f}")
    return pd.DataFrame(rows), lr, feats, test


def clough_external(B, lr, feats, thresholds):
    B = B.copy()
    B["Гібрид (LogReg)"] = lr.predict_proba(B[feats])[:, 1]
    rows = []
    for m, thr in thresholds.items():
        if m not in B:
            continue
        pred = B[m] >= thr if thr == thr else np.zeros(len(B), bool)
        tp = int((pred & B.y.astype(bool)).sum())
        rows.append({"Метод": m, "PR-AUC": average_precision_score(B.y, B[m]),
                     "precision": tp / pred.sum() if pred.sum() else np.nan,
                     "recall": tp / B.y.sum()})
    return pd.DataFrame(rows)


def comma_axes(fig):
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    fmt = FuncFormatter(lambda v, _: (f"{v:g}").replace(".", ","))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(fmt)


def plot_ci(df, name_col, val, lo, hi, ax, xlabel, highlight=None, order=None):
    import matplotlib.pyplot as plt
    d = df.set_index(name_col).loc[order].reset_index() if order is not None else df.sort_values(val)
    y = np.arange(len(d))
    colors = ["#1f4e9c" if (highlight and n == highlight) else "#9aa5b1" for n in d[name_col]]
    ax.barh(y, d[val], color=colors)
    ax.errorbar(d[val], y, xerr=[d[val] - d[lo], d[hi] - d[val]], fmt="none", ecolor="black", capsize=3, lw=1)
    for yi, (v, h) in enumerate(zip(d[val], d[hi])):
        ax.text(h + 0.01, yi, f"{v:.3f}".replace(".", ","), va="center", fontsize=9)
    ax.set_yticks(y, d[name_col])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)
    return ax


def to_records(df, nd=4):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(nd)
    return out.reset_index().to_dict("records") if out.index.name else out.to_dict("records")
