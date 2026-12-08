from __future__ import annotations

import numpy as np
import pandas as pd

from integrity_ml import anomaly, collusion, similarity
from integrity_ml.features import build_features

from .schemas import (AnalyzeRequest, AttemptFlag, CollusionGroup, IntegrityReport,
                      SimilarPair)

MIN_COHORT_ANOMALY = 15
MIN_COHORT_COLLUSION = 5


def _to_frame(req: AnalyzeRequest) -> pd.DataFrame:
    rows = []
    for att in req.attempts:
        for a in att.answers:
            rows.append({"attempt_id": att.attempt_id, "student_id": att.student_id, **a.model_dump()})
    df = pd.DataFrame(rows)
    for col in ("n_changes", "platform"):
        if col in df and df[col].isna().all():
            df = df.drop(columns=col)
        elif col in df:
            df[col] = df[col].fillna(0 if col == "n_changes" else "unknown")
    return df


def analyze(req: AnalyzeRequest, text_method: str = "TF-IDF (слова)") -> IntegrityReport:
    df = _to_frame(req)
    warnings: list[str] = []
    n = len(req.attempts)

    flags: list[AttemptFlag] = []
    if n >= MIN_COHORT_ANOMALY:
        X = build_features(df)
        raw = anomaly.ensemble_score(X)
        k = max(1, int(round(req.flag_top_share * n)))
        top = set(X.index[np.argsort(-raw)[:k]])
        student_of = df.drop_duplicates("attempt_id").set_index("attempt_id").student_id
        for att_id, sc in zip(X.index, raw):
            flagged = att_id in top
            flags.append(AttemptFlag(attempt_id=att_id, student_id=student_of[att_id], score=float(sc),
                                     flagged=flagged,
                                     reasons=anomaly.explain(X, att_id) if flagged else []))
        flags.sort(key=lambda f: -f.score)
    else:
        warnings.append(f"Аналіз поведінки пропущено: {n} спроб < {MIN_COHORT_ANOMALY}")

    groups: list[CollusionGroup] = []
    if n >= MIN_COHORT_COLLUSION:
        sets = collusion.wrong_answer_sets(df)
        ids, D = collusion.distance_matrix(sets, weighted=True, min_shared=2)
        labels = collusion.cluster_dbscan(D, eps=req.collusion_eps)
        for g in collusion.groups_from_labels(ids, labels):
            common = set.intersection(*(sets[s] for s in g))
            if len(common) < 2:
                common = collusion.shared_rare_mistakes(sets, g[0], g[1], top=10)
            groups.append(CollusionGroup(student_ids=sorted(g),
                                         shared_mistakes=[f"{q}: {a}" for q, a in sorted(common)][:10]))

    pairs: list[SimilarPair] = []
    text = df[(df.question_type == "text") & (df.answer.str.strip().str.len() >= 20)]
    for qid, sub in text.groupby("question_id"):
        if len(sub) < 2:
            continue
        for a, b, s in similarity.similar_pairs(sub.student_id.tolist(), sub.answer.tolist(),
                                                threshold=req.text_similarity_threshold,
                                                method=text_method):
            pairs.append(SimilarPair(question_id=qid, student_a=a, student_b=b, similarity=round(s, 3)))

    return IntegrityReport(quiz_id=req.quiz_id, n_attempts=n, attempts=flags, groups=groups,
                           similar_answers=pairs, warnings=warnings)
