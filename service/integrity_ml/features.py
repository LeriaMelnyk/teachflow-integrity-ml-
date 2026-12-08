from __future__ import annotations

import numpy as np
import pandas as pd

REAL_FEATURES = [
    "accuracy",
    "log_time_mean",
    "log_time_std",
    "speed_resid",
    "time_difficulty_corr",
    "fast_correct_hard",
    "guttman_errors",
    "acc_hard_minus_easy",
    "max_time_ratio",
    "change_rate",
]
SIMULATED_FEATURES = ["blur_count", "blur_time_share", "paste_count"]
FEATURES = REAL_FEATURES + SIMULATED_FEATURES

DIRECTION = {
    "accuracy": 0, "log_time_mean": 0, "log_time_std": 0, "speed_resid": +1,
    "time_difficulty_corr": -1, "fast_correct_hard": +1, "guttman_errors": +1,
    "acc_hard_minus_easy": +1, "max_time_ratio": +1, "change_rate": 0,
    "blur_count": +1, "blur_time_share": +1, "paste_count": +1,
}

HUMAN = {
    "accuracy": "частка правильних",
    "log_time_mean": "середній час",
    "log_time_std": "розкид часу",
    "speed_resid": "відповідає швидше за інших на тих самих питаннях",
    "time_difficulty_corr": "час не зростає зі складністю питання",
    "fast_correct_hard": "швидкі правильні відповіді на складні питання",
    "guttman_errors": "правильно на складних, помилки на легких (person-fit)",
    "acc_hard_minus_easy": "на складних краще, ніж на легких",
    "max_time_ratio": "дуже довга пауза на одному з питань",
    "change_rate": "нетипово часто (або ніколи) не змінює відповідь",
    "blur_count": "часто виходить з вкладки",
    "blur_time_share": "багато часу поза вкладкою",
    "paste_count": "вставки з буфера обміну",
}

MIN_GROUP = 10


def _spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def _time_norms(df: pd.DataFrame) -> pd.DataFrame:
    q = df.groupby("question_id")["log_t"].agg(med="median", q25=lambda s: s.quantile(0.25))
    out = df[["question_id"]].join(q, on="question_id")
    if "platform" in df.columns and df["platform"].nunique() > 1:
        qp = (df.groupby(["question_id", "platform"])["log_t"]
                .agg(med="median", q25=lambda s: s.quantile(0.25), n="size"))
        j = df[["question_id", "platform"]].join(qp, on=["question_id", "platform"])
        ok = j["n"] >= MIN_GROUP
        out.loc[ok, "med"] = j.loc[ok, "med"]
        out.loc[ok, "q25"] = j.loc[ok, "q25"]
    return out[["med", "q25"]]


def build_features(answers: pd.DataFrame) -> pd.DataFrame:
    df = answers.reset_index(drop=True).copy()
    df["is_correct"] = df["is_correct"].astype(float)
    df["log_t"] = np.log(np.clip(df["time_ms"], 500, None) / 1000.0)

    q_stats = df.groupby("question_id").agg(p=("is_correct", "mean"))
    q_stats["difficulty"] = 1 - q_stats["p"]
    hard_cut = q_stats["difficulty"].quantile(2 / 3)
    easy_cut = q_stats["difficulty"].quantile(1 / 3)
    q_stats["is_hard"] = q_stats["difficulty"] >= hard_cut
    q_stats["is_easy"] = q_stats["difficulty"] <= easy_cut
    df = df.join(q_stats[["difficulty", "is_hard", "is_easy"]], on="question_id")
    norms = _time_norms(df)
    df["med_log_t"], df["q25_log_t"] = norms["med"].to_numpy(), norms["q25"].to_numpy()
    df["resid"] = df["med_log_t"] - df["log_t"]
    df["fast_correct"] = (df["log_t"] < df["q25_log_t"] - 0.3) & (df["is_correct"] == 1)
    has_changes = "n_changes" in df.columns
    has_tab = {"n_blur", "blur_ms", "n_paste"} <= set(df.columns)

    rows = []
    for att, g in df.groupby("attempt_id", sort=False):
        hard, easy = g[g.is_hard], g[g.is_easy]
        d = g["difficulty"].to_numpy()
        c = g["is_correct"].to_numpy()
        c_sorted = c[np.argsort(d)]
        wrong_before = np.cumsum(1 - c_sorted) - (1 - c_sorted)
        gutt = float(np.sum(c_sorted * wrong_before))
        n_c = c.sum()
        max_g = n_c * (len(c) - n_c)
        r = {
            "attempt_id": att,
            "accuracy": c.mean(),
            "log_time_mean": g["log_t"].mean(),
            "log_time_std": g["log_t"].std(ddof=0),
            "speed_resid": g["resid"].mean(),
            "time_difficulty_corr": _spearman(d, g["log_t"].to_numpy()),
            "fast_correct_hard": hard["fast_correct"].mean() if len(hard) else 0.0,
            "guttman_errors": gutt / max_g if max_g > 0 else 0.0,
            "acc_hard_minus_easy": (hard["is_correct"].mean() if len(hard) else 0.0)
                                   - (easy["is_correct"].mean() if len(easy) else 0.0),
            "max_time_ratio": float((g["log_t"] - g["med_log_t"]).max()),
        }
        if has_changes:
            r["change_rate"] = float((g["n_changes"] > 0).mean())
        if has_tab:
            total_t = g["time_ms"].sum()
            r["blur_count"] = g["n_blur"].sum()
            r["blur_time_share"] = g["blur_ms"].sum() / total_t if total_t > 0 else 0.0
            r["paste_count"] = g["n_paste"].sum()
        rows.append(r)
    X = pd.DataFrame(rows).set_index("attempt_id")
    return X[[f for f in FEATURES if f in X.columns]]


def select(X: pd.DataFrame, which: str = "all") -> pd.DataFrame:
    cols = REAL_FEATURES if which == "real" else FEATURES
    return X[[c for c in cols if c in X.columns]]
