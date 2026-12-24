"""Detection metrics in plain NumPy: AUC, accuracy at a threshold, ECE.

Convention: ``y`` is 1 for AI-generated, 0 for real; ``p`` is P(ai).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def roc_auc(y: Sequence[int], p: Sequence[float]) -> float | None:
    """Mann-Whitney AUC with tie correction; None if one class is missing."""
    ya = np.asarray(y, dtype=np.int64)
    pa = np.asarray(p, dtype=np.float64)
    n_pos = int(ya.sum())
    n_neg = len(ya) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(pa, kind="mergesort")
    ranks = np.empty(len(pa), dtype=np.float64)
    sorted_p = pa[order]
    # average ranks over ties
    i = 0
    while i < len(sorted_p):
        j = i
        while j + 1 < len(sorted_p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum = ranks[ya == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def accuracy(y: Sequence[int], p: Sequence[float], threshold: float = 0.5) -> float:
    ya = np.asarray(y, dtype=np.int64)
    pred = (np.asarray(p, dtype=np.float64) >= threshold).astype(np.int64)
    return float((pred == ya).mean()) if len(ya) else float("nan")


def ece(y: Sequence[int], p: Sequence[float], bins: int = 15) -> float:
    """Expected calibration error of the predicted-class confidence."""
    ya = np.asarray(y, dtype=np.int64)
    pa = np.asarray(p, dtype=np.float64)
    if len(ya) == 0:
        return float("nan")
    pred = (pa >= 0.5).astype(np.int64)
    conf = np.where(pred == 1, pa, 1.0 - pa)
    correct = (pred == ya).astype(np.float64)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def summary(
    y: Sequence[int], p: Sequence[float], threshold: float = 0.5
) -> dict[str, float | int | None]:
    ya = np.asarray(y, dtype=np.int64)
    pa = np.asarray(p, dtype=np.float64)
    pred = pa >= threshold
    n_ai = int(ya.sum())
    n_real = len(ya) - n_ai
    return {
        "n": len(ya),
        "n_ai": n_ai,
        "n_real": n_real,
        "auc": roc_auc(ya, pa),
        "acc": accuracy(ya, pa, threshold),
        "tpr_ai": float(pred[ya == 1].mean()) if n_ai else None,
        "tnr_real": float((~pred[ya == 0]).mean()) if n_real else None,
        "ece": ece(ya, pa),
    }


def fit_temperature(logit_margin: Sequence[float], y: Sequence[int]) -> float:
    """Temperature T minimizing NLL of sigmoid(margin / T) (2-class softmax).

    ``logit_margin`` is logit_ai - logit_real. Golden-section search on log T.
    """
    m = np.asarray(logit_margin, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)

    def nll(log_t: float) -> float:
        z = m / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, -z) * ya + np.logaddexp(0.0, z) * (1 - ya)))

    lo, hi = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(80):
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    return float(np.exp((lo + hi) / 2))
