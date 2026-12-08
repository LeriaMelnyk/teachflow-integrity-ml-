from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from .features import DIRECTION, HUMAN


def _scale(X: pd.DataFrame) -> np.ndarray:
    return RobustScaler().fit_transform(X.to_numpy(dtype=float))


def rules_score(X: pd.DataFrame) -> np.ndarray:
    s = (X["fast_correct_hard"] >= 0.5).astype(float)
    if "blur_count" in X:
        s = s + (X["blur_count"] >= 3).astype(float) + (X["paste_count"] >= 1).astype(float)
    if "max_time_ratio" in X:
        s = s + (X["max_time_ratio"] >= np.log(4)).astype(float)
    tie = X["blur_count"] if "blur_count" in X else X["speed_resid"]
    return s.to_numpy() + 1e-3 * tie.to_numpy()


def robust_z(X: pd.DataFrame) -> pd.DataFrame:
    med = X.median()
    mad = (X - med).abs().median().replace(0, np.nan)
    z = (X - med) / (1.4826 * mad)
    std = X.std().replace(0, 1.0)
    z = z.fillna((X - X.mean()) / std).fillna(0.0)
    return z


def zscore_score(X: pd.DataFrame) -> np.ndarray:
    z = robust_z(X)
    total = np.zeros(len(X))
    for f in X.columns:
        d = DIRECTION[f]
        if d == 0:
            total += np.clip(np.abs(z[f].to_numpy()) - 2, 0, None)
        else:
            total += np.clip(d * z[f].to_numpy(), 0, None)
    return total


def iforest_score(X: pd.DataFrame, seed: int = 0, n_estimators: int = 300) -> np.ndarray:
    m = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed)
    Z = _scale(X)
    m.fit(Z)
    return -m.score_samples(Z)


def lof_score(X: pd.DataFrame, n_neighbors: int = 20) -> np.ndarray:
    m = LocalOutlierFactor(n_neighbors=n_neighbors)
    m.fit(_scale(X))
    return -m.negative_outlier_factor_


def autoencoder_score(X: pd.DataFrame, seed: int = 0) -> np.ndarray:
    Z = np.clip(_scale(X), -5, 5)
    ae = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", alpha=1e-3,
                      max_iter=3000, random_state=seed)
    ae.fit(Z, Z)
    return ((ae.predict(Z) - Z) ** 2).mean(axis=1)


def _rank01(s):
    r = pd.Series(s).rank(method="average").to_numpy()
    return (r - 1) / max(len(r) - 1, 1)


def ensemble_score(X: pd.DataFrame, seed: int = 0) -> np.ndarray:
    return 0.5 * _rank01(zscore_score(X)) + 0.5 * _rank01(iforest_score(X, seed))


DETECTORS = {
    "Правила (бейзлайн)": lambda X, seed=0: rules_score(X),
    "Robust z-score": lambda X, seed=0: zscore_score(X),
    "Isolation Forest": lambda X, seed=0: iforest_score(X, seed),
    "LOF": lambda X, seed=0: lof_score(X),
    "Autoencoder": lambda X, seed=0: autoencoder_score(X, seed),
    "Ансамбль (z-score + IF)": lambda X, seed=0: ensemble_score(X, seed),
}


def explain(X: pd.DataFrame, attempt_id: str, top: int = 3) -> list[str]:
    z = robust_z(X).loc[attempt_id]
    contrib = {}
    for f in X.columns:
        d = DIRECTION[f]
        contrib[f] = abs(z[f]) if d == 0 else d * z[f]
    best = sorted(contrib.items(), key=lambda kv: -kv[1])[:top]
    return [f"{HUMAN[f]} (z={contrib[f]:+.1f}, значення={X.loc[attempt_id, f]:.2f})"
            for f, v in best if v > 1.5]
