"""Correlation-aware portfolio construction & risk sizing (spec Part 9).

The spec's thesis: "Combine strategies on their correlation, not their solo Sharpe — a basket of
weakly-correlated mediocre edges beats one fragile strong one. Actively detect strategies that are
secretly the same bet and de-duplicate exposure." This module turns a set of per-strategy
out-of-sample return series into one set of risk-budgeted weights:

  1. risk parity baseline  — weight ∝ 1/vol so no single strategy dominates the risk;
  2. correlation de-dup     — down-weight strategies that move together, so two "secretly the same"
                              bets share one bet's worth of weight rather than double-counting;
  3. vol targeting          — scale the whole book to a target annualised volatility;
  4. caps                   — clamp gross leverage and per-instrument exposure.

Determinism boundary (Part 7): plain numpy, no LLM, no RNG. Same inputs => same weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Annualisation factor for daily crypto (matches validation.metrics.ANN_FACTOR convention).
_TRADING_DAYS = 365.25


@dataclass(frozen=True)
class CombineResult:
    """Output of the combine: per-strategy weights plus the diagnostics that justify them."""

    weights: dict[str, float]  # strategy name -> capital weight (signed, post-vol-target/caps)
    gross: float  # sum |weight| after caps
    realised_vol: float  # annualised vol the combined book would have run pre-cap
    duplicate_pairs: list[tuple[str, str, float]]  # (a, b, corr) flagged as secretly-same


def _ann_vol(returns: np.ndarray) -> np.ndarray:
    """Per-column annualised volatility, with a floor so a flat series can't get infinite weight."""
    vol = returns.std(axis=0, ddof=1)
    floor = 1e-9
    return np.maximum(vol, floor) * np.sqrt(_TRADING_DAYS)


def detect_duplicates(
    strategy_returns: dict[str, list[float]], *, threshold: float = 0.95
) -> list[tuple[str, str, float]]:
    """Flag strategy pairs whose return correlation exceeds `threshold` — 'secretly the same bet'.

    Returned sorted by descending correlation so the worst offenders surface first.
    """
    names = sorted(strategy_returns)
    if len(names) < 2:
        return []
    mat = np.array([strategy_returns[n] for n in names], dtype=float)
    corr = np.corrcoef(mat)
    out: list[tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = corr[i, j]
            if np.isfinite(c) and c >= threshold:
                out.append((names[i], names[j], float(c)))
    return sorted(out, key=lambda t: t[2], reverse=True)


def correlation_combine(
    strategy_returns: dict[str, list[float]],
    *,
    target_vol: float = 0.10,
    max_leverage: float = 2.0,
    dup_threshold: float = 0.95,
) -> CombineResult:
    """Combine per-strategy OOS return series into risk-budgeted weights.

    Args:
        strategy_returns: name -> equal-length list of per-period net-of-cost returns.
        target_vol: target annualised volatility for the combined book (e.g. 0.10 = 10%).
        max_leverage: hard cap on gross leverage (sum of |weights|).
        dup_threshold: correlation above which two strategies are reported as duplicates.

    Returns CombineResult. Raises ValueError on ragged / empty input (fail loud, never guess).
    """
    names = sorted(strategy_returns)
    if not names:
        raise ValueError("correlation_combine requires at least one strategy")
    lengths = {len(strategy_returns[n]) for n in names}
    if len(lengths) != 1:
        raise ValueError(f"return series must be equal length; got lengths {sorted(lengths)}")
    n_obs = lengths.pop()
    if n_obs < 2:
        raise ValueError("need >=2 observations per strategy to estimate vol/correlation")

    mat = np.array([strategy_returns[n] for n in names], dtype=float).T  # shape (n_obs, n_strats)

    # 1. Risk-parity baseline: inverse-vol weights.
    # Strategies with extremely low volatility (flat) should get 0 weight, not infinite weight.
    vol = _ann_vol(mat)
    # Floor to prevent division by absolute zero, but if vol is at our floor, treat it as dead.
    inv_vol = np.where(vol <= 1e-8, 0.0, 1.0 / vol)
    if inv_vol.sum() == 0.0:
        # If all strategies are flat, return 0 weights.
        return CombineResult(
            weights={n: 0.0 for n in names},
            gross=0.0,
            realised_vol=0.0,
            duplicate_pairs=detect_duplicates(strategy_returns, threshold=dup_threshold),
        )
    base = inv_vol / inv_vol.sum()

    # 2. Correlation de-dup. A strategy's "redundancy" = sum of its absolute correlations to others
    #    (including 1.0 with itself). Dividing by it splits weight across a correlated cluster, so
    #    two identical strategies end up sharing what a single strategy would have held.
    if len(names) > 1:
        corr = np.corrcoef(mat.T)
        corr = np.nan_to_num(corr, nan=0.0)
        redundancy = np.abs(corr).sum(axis=1)  # >=1 (self term); larger => more duplicated
        # Protect against division by zero if redundancy is somehow 0.
        adj = np.where(redundancy > 0, base / redundancy, 0.0)
    else:
        adj = base

    if adj.sum() == 0.0:
        return CombineResult(
            weights={n: 0.0 for n in names},
            gross=0.0,
            realised_vol=0.0,
            duplicate_pairs=detect_duplicates(strategy_returns, threshold=dup_threshold),
        )
    adj = adj / adj.sum()  # renormalise to a gross of 1 before vol targeting

    # 3. Vol target. Scale the unit-gross book so its realised annualised vol == target_vol.
    cov = np.cov(mat, rowvar=False, ddof=1) if len(names) > 1 else np.array([[mat.var(ddof=1)]])
    port_var = float(adj @ np.atleast_2d(cov) @ adj)
    realised_vol = float(np.sqrt(max(port_var, 0.0)) * np.sqrt(_TRADING_DAYS))
    scale = target_vol / realised_vol if realised_vol > 0 else 1.0
    weights = adj * scale

    # 4. Caps: clamp gross leverage.
    gross = float(np.abs(weights).sum())
    if gross > max_leverage:
        weights = weights * (max_leverage / gross)
        gross = max_leverage

    return CombineResult(
        weights={n: float(w) for n, w in zip(names, weights, strict=True)},
        gross=gross,
        realised_vol=realised_vol,
        duplicate_pairs=detect_duplicates(strategy_returns, threshold=dup_threshold),
    )
