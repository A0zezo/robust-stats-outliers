"""Robust statistics: median/MAD z-scores, IQR fences, trimmed and Huber means vs plain mean."""
from __future__ import annotations
import numpy as np


def median(x) -> float:
    return float(np.median(np.asarray(x, dtype=float)))


def mad(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.median(np.abs(x - np.median(x))))


def robust_z(x) -> np.ndarray:
    """Modified z-score: 0.6745 * (x - median) / MAD. |z| > 3.5 is the usual flag."""
    x = np.asarray(x, dtype=float)
    m = mad(x)
    if m == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - np.median(x)) / m


def iqr_fences(x, k: float = 1.5) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def trimmed_mean(x, prop: float = 0.1) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if not 0 <= prop < 0.5:
        raise ValueError("prop in [0, 0.5)")
    n = int(len(x) * prop)
    return float(x[n:len(x) - n].mean()) if len(x) - 2 * n else float(x.mean())


def huber_mean(x, c: float = 1.345, iters: int = 50) -> float:
    """Iteratively reweighted mean with Huber weights (robust to outliers)."""
    x = np.asarray(x, dtype=float)
    loc = np.median(x)
    s = mad(x) * 1.4826 or x.std() or 1.0
    for _ in range(iters):
        r = (x - loc) / (s + 1e-12)
        w = np.where(np.abs(r) <= c, 1.0, c / np.maximum(np.abs(r), 1e-12))
        loc = float((w * x).sum() / w.sum())
    return loc


def flag_outliers(x, method: str = "mad") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if method == "mad":
        return np.abs(robust_z(x)) > 3.5
    if method == "iqr":
        lo, hi = iqr_fences(x)
        return (x < lo) | (x > hi)
    if method == "z":
        return np.abs((x - x.mean()) / (x.std() or 1.0)) > 3
    raise ValueError(f"unknown method {method!r}")
