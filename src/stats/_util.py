from __future__ import annotations

import numpy as np
import pandas as pd


def div(a, b):
    """Safe division: NaN where the denominator is 0."""
    a = pd.Series(a) if not isinstance(a, pd.Series) else a
    b = pd.Series(b, index=a.index) if not isinstance(b, pd.Series) else b
    return a.astype(float) / b.astype(float).where(b != 0)


def sdiv(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def shrink(successes, n, prior_rate, k: float):
    """Bayesian shrinkage of a rate toward a prior with pseudo-count k."""
    return (np.asarray(successes, float) + k * np.asarray(prior_rate, float)) / (np.asarray(n, float) + k)


def overs_str(balls: int) -> str:
    balls = int(balls)
    return f"{balls // 6}.{balls % 6}" if balls % 6 else f"{balls // 6}"
