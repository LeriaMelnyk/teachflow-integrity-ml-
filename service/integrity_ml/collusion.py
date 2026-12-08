from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN, AgglomerativeClustering


def wrong_answer_sets(answers: pd.DataFrame, exclude_questions=None) -> dict[str, set[tuple[str, str]]]:
    wrong = answers[~answers["is_correct"].astype(bool)]
    if exclude_questions is not None:
        wrong = wrong[~wrong["question_id"].isin(set(exclude_questions))]
    sets = {sid: set() for sid in answers["student_id"].unique()}
    for sid, q, a in wrong[["student_id", "question_id", "answer"]].itertuples(index=False):
        sets[sid].add((q, str(a).strip().lower()))
    return sets


def distance_matrix(sets: dict, weighted: bool = True, min_shared: int = 2) -> tuple[list[str], np.ndarray]:
    ids = list(sets)
    n = len(ids)
    counts: dict = {}
    for s in sets.values():
        for item in s:
            counts[item] = counts.get(item, 0) + 1
    w = {k: (np.log(n / c) if weighted else 1.0) for k, c in counts.items()}
    D = np.ones((n, n))
    np.fill_diagonal(D, 0.0)
    for i in range(n):
        si = sets[ids[i]]
        if not si:
            continue
        for j in range(i + 1, n):
            sj = sets[ids[j]]
            if not sj:
                continue
            inter = si & sj
            if len(inter) < min_shared:
                continue
            union = si | sj
            sim = sum(w[x] for x in inter) / max(sum(w[x] for x in union), 1e-9)
            D[i, j] = D[j, i] = 1.0 - sim
    return ids, np.clip(D, 0.0, 1.0)


def cluster_dbscan(D, eps=0.45, min_samples=2):
    return DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(D)


def cluster_agglomerative(D, threshold=0.6):
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=threshold).fit_predict(D)
    sizes = np.bincount(labels)
    return np.where(sizes[labels] > 1, labels, -1)


def cluster_pairwise(D, threshold=0.6):
    A = (D < threshold).astype(int)
    np.fill_diagonal(A, 0)
    _, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels)
    return np.where(sizes[labels] > 1, labels, -1)


def groups_from_labels(ids, labels) -> list[list[str]]:
    out: dict[int, list[str]] = {}
    for sid, l in zip(ids, labels):
        if l != -1:
            out.setdefault(int(l), []).append(sid)
    return list(out.values())


def shared_rare_mistakes(sets, a: str, b: str, top: int = 5):
    return sorted(sets[a] & sets[b])[:top]
