"""Shapley attribution of the LODO gap to the three factors (Zhang et al. 2023 style).

Players are the factors A, L, P; the value of a coalition S is the reduction in the gap
when exactly the factors in S are switched on:  v(S) = gap(empty) - gap(S).
The Shapley values sum to v(ALL) = gap(---) - gap(ALP), the part of the gap the three
factors jointly close; the remainder gap(ALP) is reported as unexplained.
"""

from __future__ import annotations

import itertools
from math import factorial

FACTORS = ("A", "L", "P")


def coalition_name(s: frozenset[str]) -> str:
    return "".join(f if f in s else "-" for f in FACTORS)


def shapley(gap: dict[str, float]) -> dict[str, float]:
    """gap maps config names ('---', 'A--', ..., 'ALP') to the measured gap."""
    n = len(FACTORS)
    base = gap[coalition_name(frozenset())]
    v = lambda s: base - gap[coalition_name(frozenset(s))]
    phi = {}
    for f in FACTORS:
        others = [g for g in FACTORS if g != f]
        total = 0.0
        for k in range(n):
            for s in itertools.combinations(others, k):
                wgt = factorial(k) * factorial(n - k - 1) / factorial(n)
                total += wgt * (v(set(s) | {f}) - v(s))
        phi[f] = total
    phi["unexplained"] = gap[coalition_name(frozenset(FACTORS))]
    phi["total_gap"] = base
    return phi
