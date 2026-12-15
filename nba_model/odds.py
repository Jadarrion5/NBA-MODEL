"""Price conversions, no-vig fair probabilities, expected value and closing line value.

Conventions:
  decimal price  total return per 1 unit (2.0 = even money); always > 1
  american price +150 / -110
  probability    0 to 1

No-vig methods (setting NO_VIG_METHOD in config can switch between them):
  multiplicative  divide each implied probability by their sum. Simple and the
                  most common choice.
  power           find k so that the implied probabilities raised to k sum to 1.
                  Takes more margin off long prices than short ones, which
                  matches how books tend to shade underdogs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def american_to_decimal(american: float) -> float:
    if american == 0 or -100 < american < 100:
        raise ValueError(f"invalid American price: {american}")
    return 1 + american / 100 if american > 0 else 1 + 100 / -american


def decimal_to_american(decimal: float) -> float:
    _check_decimal(decimal)
    return (decimal - 1) * 100 if decimal >= 2 else -100 / (decimal - 1)


def implied_prob(decimal: float) -> float:
    _check_decimal(decimal)
    return 1 / decimal


def fair_decimal(prob: float) -> float:
    """Decimal price with no margin for a given probability."""
    if not 0 < prob < 1:
        raise ValueError(f"probability must be between 0 and 1: {prob}")
    return 1 / prob


def overround(decimals: Sequence[float]) -> float:
    """Book margin: sum of implied probabilities minus 1 (0.0476 for -110/-110)."""
    return sum(implied_prob(d) for d in decimals) - 1


def no_vig(decimals: Sequence[float], method: str = "multiplicative") -> list[float]:
    """Fair probabilities for all outcomes of one market (two-way or more)."""
    if len(decimals) < 2:
        raise ValueError("need every outcome of the market to remove the margin")
    implied = np.array([implied_prob(d) for d in decimals])
    if method == "multiplicative":
        fair = implied / implied.sum()
    elif method == "power":
        fair = implied ** _power_k(implied)
    else:
        raise ValueError(f"unknown no-vig method: {method}")
    return [float(p) for p in fair]


def _power_k(implied: np.ndarray, tol: float = 1e-12) -> float:
    """Solve sum(implied ** k) = 1 by bisection. k > 1 when there is a margin."""
    lo, hi = 0.01, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if (implied ** mid).sum() > 1:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def expected_value(prob: float, decimal: float) -> float:
    """Expected profit per 1 unit at this price if prob is the true probability."""
    _check_decimal(decimal)
    if not 0 <= prob <= 1:
        raise ValueError(f"probability must be between 0 and 1: {prob}")
    return prob * decimal - 1


def closing_line_value(price_taken: float, closing_fair_prob: float) -> float:
    """How much better the price taken was than the no-vig closing price.

    Equal to the expected value of the price taken if the closing no-vig
    probability is the true one. Positive = beat the close.
    """
    return expected_value(closing_fair_prob, price_taken)


def _check_decimal(decimal: float) -> None:
    if not decimal > 1:
        raise ValueError(f"decimal price must be greater than 1: {decimal}")
