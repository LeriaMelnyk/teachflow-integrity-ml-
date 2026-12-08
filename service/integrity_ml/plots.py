from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#64748b"]


def bar_metrics(df: pd.DataFrame, metric: str, by: str, title: str, ax=None, err: str | None = None):
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    d = df.sort_values(metric)
    ax.barh(d[by], d[metric], xerr=d[err] if err else None, color=PALETTE[0], alpha=0.85)
    offs = d[err].fillna(0).to_numpy() if err else np.zeros(len(d))
    for y, (v, o) in enumerate(zip(d[metric], offs)):
        ax.text(v + o + 0.015, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_title(title)
    ax.set_xlabel(metric)
    ax.grid(axis="x", alpha=0.3)
    return ax


def roc_curves(y, scores: dict, title: str, ax=None):
    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    for (name, s), c in zip(scores.items(), PALETTE):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=name, color=c, lw=1.8)
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    return ax


def feature_boxplots(X: pd.DataFrame, labels: pd.Series, features: list[str], ncols=4):
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows))
    order = [r for r in ["honest", "lookup", "leaked_key", "colluder"] if r in set(labels)]
    for ax, f in zip(axes.ravel(), features):
        ax.boxplot([X.loc[labels == r, f] for r in order], showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), order)
        ax.set_title(f, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def sweep_plot(df: pd.DataFrame, x: str, y: str, hue: str, title: str, ax=None):
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    for (name, g), c in zip(df.groupby(hue), PALETTE):
        g = g.groupby(x)[y].mean()
        ax.plot(g.index, g.values, marker="o", ms=3, label=name, color=c)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return ax
