from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CohortConfig:
    n_students: int = 300
    n_questions: int = 20
    share_lookup: float = 0.04
    share_leaked: float = 0.03
    share_colluders: float = 0.06
    group_size: tuple[int, int] = (3, 5)
    share_distractible: float = 0.10
    share_fast_strong: float = 0.08
    cheat_intensity: float = 1.0
    n_rare_wrong: int = 40
    seed: int = 0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Cohort:
    attempts: pd.DataFrame
    answers: pd.DataFrame
    questions: pd.DataFrame
    config: CohortConfig = field(repr=False)


def generate_cohort(cfg: CohortConfig | None = None) -> Cohort:
    cfg = cfg or CohortConfig()
    rng = np.random.default_rng(cfg.seed)
    S, Q = cfg.n_students, cfg.n_questions

    b = rng.normal(0.0, 1.0, Q)
    a = rng.uniform(0.8, 2.0, Q)
    beta = np.log(35) + 0.35 * b + rng.normal(0, 0.15, Q)
    p_misc = rng.uniform(0.3, 0.7, Q)
    questions = pd.DataFrame({"question_id": [f"q{j:02d}" for j in range(Q)],
                              "b": b, "a": a, "beta": beta, "p_misc": p_misc})
    zipf_w = 1.0 / np.arange(1, cfg.n_rare_wrong + 1) ** 1.1
    zipf_w /= zipf_w.sum()

    roles = np.array(["honest"] * S, dtype=object)
    group = np.full(S, -1)
    idx = rng.permutation(S)
    pos = 0
    n_col = int(round(cfg.share_colluders * S))
    gid = 0
    while n_col - (pos) >= cfg.group_size[0]:
        k = int(rng.integers(cfg.group_size[0], cfg.group_size[1] + 1))
        k = min(k, n_col - pos)
        members = idx[pos:pos + k]
        roles[members] = "colluder"
        group[members] = gid
        gid += 1
        pos += k
    for role, share in (("lookup", cfg.share_lookup), ("leaked_key", cfg.share_leaked)):
        n = int(round(share * S))
        roles[idx[pos:pos + n]] = role
        pos += n
    honest_idx = idx[pos:]
    n_dis = int(round(cfg.share_distractible * S))
    n_fast = int(round(cfg.share_fast_strong * S))
    honest_kind = np.array(["normal"] * S, dtype=object)
    honest_kind[honest_idx[:n_dis]] = "distractible"
    honest_kind[honest_idx[n_dis:n_dis + n_fast]] = "fast_strong"

    theta = rng.normal(0, 1, S)
    tau = rng.normal(0, 0.25, S)
    fs = honest_kind == "fast_strong"
    theta[fs] = rng.normal(1.8, 0.4, fs.sum())
    tau[fs] = rng.normal(0.6, 0.15, fs.sum())

    I = cfg.cheat_intensity

    def honest_answer(s, q):
        correct = rng.random() < _sigmoid(a[q] * (theta[s] - b[q]))
        if correct:
            ans = "C"
        elif rng.random() < p_misc[q]:
            ans = f"M{int(rng.integers(1, 3))}"
        else:
            ans = f"W{int(rng.choice(cfg.n_rare_wrong, p=zipf_w))}"
        t = np.exp(beta[q] - tau[s] + rng.normal(0, 0.35))
        n_blur = rng.poisson(0.4 if honest_kind[s] == "distractible" else 0.04)
        blur_ms = float(sum(rng.exponential(6000) for _ in range(n_blur)))
        n_paste = int(rng.random() < 0.005)
        return ans, t * 1000 + blur_ms, n_blur, blur_ms, n_paste

    group_sheet = {}
    for g in range(gid):
        members = np.where(group == g)[0]
        src = members[np.argmax(theta[members])]
        group_sheet[g] = [honest_answer(src, q)[0] for q in range(Q)]

    rows = []
    for s in range(S):
        for q in range(Q):
            ans, t_ms, n_blur, blur_ms, n_paste = honest_answer(s, q)
            role = roles[s]
            if role == "lookup" and ans != "C" and rng.random() < 0.75 * I:
                n_blur = int(rng.integers(1, 4))
                blur_ms = float(rng.uniform(15000, 80000))
                t_ms = t_ms + blur_ms
                n_paste = int(rng.random() < 0.5 * I)
                ans = "C" if rng.random() < 0.85 else ans
            elif role == "leaked_key" and rng.random() < 0.8 * I:
                ans = "C"
                t_ms = float(np.exp(rng.normal(np.log(9), 0.3)) * 1000)
                n_blur = int(rng.random() < 0.1)
                blur_ms = float(rng.uniform(1000, 4000)) * n_blur
                t_ms += blur_ms
            elif role == "colluder" and rng.random() < 0.8 * I:
                ans = group_sheet[group[s]][q]
                if rng.random() < 0.3 * I:
                    extra = int(rng.integers(1, 3))
                    add = float(rng.uniform(5000, 30000))
                    n_blur += extra
                    blur_ms += add
                    t_ms += add
            rows.append((f"att{s:04d}", f"st{s:04d}", questions.question_id[q], ans,
                         ans == "C", float(t_ms), int(n_blur), float(blur_ms), int(n_paste)))

    answers = pd.DataFrame(rows, columns=["attempt_id", "student_id", "question_id", "answer",
                                          "is_correct", "time_ms", "n_blur", "blur_ms", "n_paste"])
    attempts = pd.DataFrame({
        "attempt_id": [f"att{s:04d}" for s in range(S)],
        "student_id": [f"st{s:04d}" for s in range(S)],
        "role": roles, "honest_kind": np.where(roles == "honest", honest_kind, "-"),
        "group_id": group, "theta": theta, "tau": tau,
    })
    attempts["is_cheater"] = attempts.role != "honest"
    return Cohort(attempts=attempts, answers=answers, questions=questions, config=cfg)
