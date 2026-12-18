"""Confidence calibration using logistic (Platt-style) scaling."""
from __future__ import annotations

import math


def calibrate_confidence(
    raw_score: float,
    margin: float,
    clear: bool,
    exact_code: bool,
    preflight_verified: bool = True,
) -> float:
    """Map raw retrieval evidence + margin to a calibrated probability-like score in [0, 0.98]."""
    if raw_score <= 0.0:
        return 0.0
    # Logistic combination of evidence strength, runner-up separation, and exact code match.
    z = (
        -1.65
        + 4.10 * min(1.0, raw_score)
        + 2.40 * min(0.25, max(0.0, margin))
        + (0.95 if exact_code else 0.0)
        + (0.20 if preflight_verified else -0.45)
    )
    prob = 1.0 / (1.0 + math.exp(-z))
    if not clear:
        prob *= 0.42
    return round(max(0.0, min(0.98, prob)), 4)
