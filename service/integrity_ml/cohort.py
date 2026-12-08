from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .synthetic import Cohort

LETTERS = np.array(list("ABCD"))


def greedy_path(fa: pd.DataFrame, max_questions: int = 40, candidate_top: int = 300) -> dict:
    top = fa.content_id.value_counts().head(candidate_top).index
    sub = fa.loc[fa.content_id.isin(top), ["user_id", "content_id"]]
    u_codes, u_idx = pd.factorize(sub.user_id)
    q_codes, q_idx = pd.factorize(sub.content_id)
    M = np.zeros((len(u_idx), len(q_idx)), dtype=bool)
    M[u_codes, q_codes] = True
    users = np.ones(len(u_idx), dtype=bool)
    chosen, rows = [], []
    for k in range(max_questions):
        counts = M[users].sum(axis=0)
        counts[chosen] = -1
        best = int(counts.argmax())
        if counts[best] <= 0:
            break
        users &= M[:, best]
        chosen.append(best)
        rows.append({"питань": k + 1, "question_id": int(q_idx[best]), "студентів": int(users.sum())})
    return {"path": pd.DataFrame(rows), "M": M, "chosen": chosen, "u_idx": u_idx, "q_idx": q_idx}


def pick_k(path: pd.DataFrame, min_users: int, max_questions: int) -> int:
    ok = path[(path["студентів"] >= min_users) & (path["питань"] <= max_questions)]
    return int(ok["питань"].max()) if len(ok) else 0


def exam_from_path(g: dict, k: int) -> tuple[list[int], np.ndarray]:
    cols = g["chosen"][:k]
    users = g["M"][:, cols].all(axis=1) if k else np.zeros(len(g["u_idx"]), bool)
    return [int(g["q_idx"][c]) for c in cols], np.asarray(g["u_idx"])[users]


def select_common_exam(fa: pd.DataFrame, n_questions: int = 20, min_users: int = 600,
                       candidate_top: int = 300) -> tuple[list[int], np.ndarray]:
    g = greedy_path(fa, n_questions, candidate_top)
    k = max(min(10, len(g["chosen"])), pick_k(g["path"], min_users, n_questions))
    return exam_from_path(g, k)


def build_pool(fa: pd.DataFrame, questions: pd.DataFrame, exam: list[int], users):
    pool = fa[fa.content_id.isin(exam) & fa.user_id.isin(users)].copy()
    med = pool.groupby("content_id")["elapsed_ms"].transform("median")
    bad = pool["elapsed_ms"].isna() | (pool["elapsed_ms"] <= 0) | (pool["elapsed_ms"] > 300_000)
    pool.loc[bad, "elapsed_ms"] = med[bad]
    qi = questions.set_index("question_id").loc[exam, ["correct_answer", "part"]].copy()
    qstats = pool.groupby("content_id").agg(p_correct=("answered_correctly", "mean"),
                                            t_med=("elapsed_ms", "median"),
                                            t_q10=("elapsed_ms", lambda s: s.quantile(0.10)))
    qi = qi.join(qstats)
    qi.index.name = "question_id"
    out = pd.DataFrame({
        "student_id_raw": pool.user_id.to_numpy(),
        "question_id_raw": pool.content_id.to_numpy(),
        "answer": LETTERS[pool.user_answer.clip(0, 3).to_numpy()],
        "is_correct": pool.answered_correctly.astype(bool).to_numpy(),
        "time_ms": pool.elapsed_ms.astype(float).to_numpy(),
        "n_changes": (pool["n_changes"].fillna(0).astype(int).to_numpy()
                      if "n_changes" in pool else np.zeros(len(pool), int)),
        "platform": (pool["platform"].astype(str).to_numpy() if "platform" in pool
                     else np.array(["unknown"] * len(pool))),
    })
    return out, qi.reset_index()


@dataclass
class CohortConfig:
    n_students: int = 300
    share_lookup: float = 0.04
    share_leaked: float = 0.03
    share_colluders: float = 0.06
    group_size: tuple[int, int] = (3, 5)
    share_distractible: float = 0.10
    cheat_intensity: float = 1.0
    simulate_tab_events: bool = True
    platform: str | None = None
    seed: int = 0


def student_platform(pool: pd.DataFrame) -> pd.Series:
    return pool.groupby("student_id_raw")["platform"].agg(lambda s: s.mode().iat[0])


def make_cohort(pool: pd.DataFrame, qinfo: pd.DataFrame, cfg: CohortConfig | None = None) -> Cohort:
    cfg = cfg or CohortConfig()
    rng = np.random.default_rng(cfg.seed)
    I = cfg.cheat_intensity
    all_users = pool.student_id_raw.unique()
    if cfg.platform:
        sp = student_platform(pool)
        all_users = sp.index[sp == cfg.platform].to_numpy()
    S = min(cfg.n_students, len(all_users))
    users = rng.choice(all_users, S, replace=False)
    qids = qinfo.question_id.tolist()
    Q = len(qids)
    qpos = {q: j for j, q in enumerate(qids)}
    correct_letter = LETTERS[qinfo.correct_answer.clip(0, 3).to_numpy()]

    fast_times = []
    for q in qids:
        c = pool[(pool.question_id_raw == q) & pool.is_correct]
        thr = c.time_ms.quantile(0.10)
        fast_times.append(c.time_ms[c.time_ms <= thr].to_numpy())

    sub = pool[pool.student_id_raw.isin(users)]
    upos = {u: i for i, u in enumerate(users)}
    A = np.empty((S, Q), dtype=object)
    C = np.zeros((S, Q), dtype=bool)
    T = np.zeros((S, Q))
    N = np.zeros((S, Q), dtype=int)
    P = np.empty((S, Q), dtype=object)
    for u, q, a, c, t, n, p in sub[["student_id_raw", "question_id_raw", "answer", "is_correct",
                                    "time_ms", "n_changes", "platform"]].itertuples(index=False):
        i, j = upos[u], qpos[q]
        A[i, j], C[i, j], T[i, j], N[i, j], P[i, j] = a, c, t, n, p

    roles = np.array(["honest"] * S, dtype=object)
    group = np.full(S, -1)
    idx = rng.permutation(S)
    pos, gid = 0, 0
    n_col = int(round(cfg.share_colluders * S))
    while n_col - pos >= cfg.group_size[0]:
        k = min(int(rng.integers(cfg.group_size[0], cfg.group_size[1] + 1)), n_col - pos)
        roles[idx[pos:pos + k]] = "colluder"
        group[idx[pos:pos + k]] = gid
        gid += 1
        pos += k
    for role, share in (("lookup", cfg.share_lookup), ("leaked_key", cfg.share_leaked)):
        n = int(round(share * S))
        roles[idx[pos:pos + n]] = role
        pos += n
    honest_kind = np.array(["normal"] * S, dtype=object)
    if cfg.simulate_tab_events:
        honest_kind[idx[pos:][:int(round(cfg.share_distractible * S))]] = "distractible"

    sheets = {}
    for g in range(gid):
        m = np.where(group == g)[0]
        src = m[np.argmax(C[m].sum(axis=1))]
        sheets[g] = (A[src].copy(), C[src].copy())

    tab = cfg.simulate_tab_events
    rows = []
    for i in range(S):
        for j in range(Q):
            ans, cor, t, nch = A[i, j], bool(C[i, j]), float(T[i, j]), int(N[i, j])
            n_blur, blur_ms, n_paste = 0, 0.0, 0
            if tab:
                n_blur = int(rng.poisson(0.4 if honest_kind[i] == "distractible" else 0.04))
                blur_ms = float(sum(rng.exponential(6000) for _ in range(n_blur)))
                n_paste = int(rng.random() < 0.005)
                t += blur_ms
            role = roles[i]
            if role == "lookup" and not cor and rng.random() < 0.75 * I:
                add = float(rng.uniform(15000, 80000))
                t += add
                if tab:
                    n_blur, blur_ms = int(rng.integers(1, 4)), add
                    n_paste = int(rng.random() < 0.3 * I)
                if rng.random() < 0.85:
                    ans, cor = correct_letter[j], True
            elif role == "leaked_key" and rng.random() < 0.8 * I:
                ans, cor, nch = correct_letter[j], True, 0
                ft = fast_times[j]
                t = float(rng.choice(ft)) if len(ft) else t * 0.3
                n_blur, blur_ms = 0, 0.0
            elif role == "colluder" and rng.random() < 0.8 * I:
                sa, sc = sheets[group[i]]
                ans, cor = sa[j], bool(sc[j])
                if rng.random() < 0.3 * I:
                    add = float(rng.uniform(5000, 30000))
                    t += add
                    if tab:
                        n_blur, blur_ms = n_blur + int(rng.integers(1, 3)), blur_ms + add
            r = (f"att{i:04d}", f"st{int(users[i])}", f"q{qids[j]}", ans, cor, t, nch, P[i, j])
            rows.append(r + ((n_blur, blur_ms, n_paste) if tab else ()))

    cols = ["attempt_id", "student_id", "question_id", "answer", "is_correct", "time_ms",
            "n_changes", "platform"] + (["n_blur", "blur_ms", "n_paste"] if tab else [])
    answers = pd.DataFrame(rows, columns=cols)
    attempts = pd.DataFrame({"attempt_id": [f"att{i:04d}" for i in range(S)],
                             "student_id": [f"st{int(u)}" for u in users],
                             "role": roles, "group_id": group})
    acc, speed = C.mean(axis=1), np.median(T, axis=1)
    fast_strong = (acc >= np.quantile(acc, 0.85)) & (speed <= np.quantile(speed, 0.25))
    hk = np.where(roles == "honest", honest_kind, "-")
    hk = np.where((roles == "honest") & (honest_kind == "normal") & fast_strong, "fast_strong", hk)
    attempts["honest_kind"] = hk
    attempts["platform"] = [pd.Series(P[i]).mode().iat[0] for i in range(S)]
    attempts["is_cheater"] = attempts.role != "honest"
    questions = qinfo.assign(question_id=[f"q{q}" for q in qids])
    return Cohort(attempts=attempts, answers=answers, questions=questions, config=cfg)
