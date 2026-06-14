"""Robustness checks (spec Part 6, F6.7/F6.8).

A real edge sits on a broad parameter *plateau*, survives across market *regimes*
(bull/bear, high/low vol), and is not a single lucky path — the *bootstrap* gives a
distribution of outcomes instead of one point estimate. Knife-edge peaks, regime-specific
flukes and single-path luck are exactly how a backtest fools you; these functions surface them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

import numpy as np

if TYPE_CHECKING:
    from _typeshed import SupportsRichComparison

K = TypeVar("K", bound="SupportsRichComparison")


@dataclass(frozen=True)
class PlateauResult:
    is_plateau: bool
    peak_param: object
    peak_score: float
    plateau_width: int  # contiguous params (incl. peak) within the plateau band


def parameter_plateau(
    scores: Mapping[K, float],
    plateau_fraction: float = 0.5,
    min_width: int = 3,
) -> PlateauResult:
    """Decide whether the best parameter sits on a broad plateau, not a sharp spike.

    `scores` maps a (sortable) parameter value to its OOS performance metric. Starting from
    the peak, we walk to both neighbours and count how many *contiguous* parameter settings
    retain at least `plateau_fraction` of the peak score (and the peak must itself be
    positive). A knife-edge peak — neighbours collapsing toward zero — yields width 1 and
    fails; a broad plateau yields width >= `min_width` and passes.
    """
    if not scores:
        return PlateauResult(False, None, 0.0, 0)

    items = sorted(scores.items(), key=lambda kv: kv[0])
    params = [k for k, _ in items]
    vals = [float(v) for _, v in items]

    peak_idx = int(np.argmax(vals))
    peak_score = vals[peak_idx]

    if peak_score <= 0.0:
        # No positive edge anywhere → not a plateau worth promoting.
        return PlateauResult(False, params[peak_idx], peak_score, 0)

    band = plateau_fraction * peak_score

    width = 1
    # walk left
    i = peak_idx - 1
    while i >= 0 and vals[i] >= band:
        width += 1
        i -= 1
    # walk right
    i = peak_idx + 1
    while i < len(vals) and vals[i] >= band:
        width += 1
        i += 1

    return PlateauResult(width >= min_width, params[peak_idx], peak_score, width)


@dataclass(frozen=True)
class RegimeResult:
    survives: bool
    per_regime: dict[str, float] = field(default_factory=dict)  # regime -> mean net return
    per_regime_n: dict[str, int] = field(default_factory=dict)  # regime -> sample count


def _backward_window_stats(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-index trailing mean and std over the prior `window` samples (min 1 sample).

    Point-in-time by construction: index t uses only x[max(0, t-window+1) .. t].
    """
    n = len(x)
    means = np.empty(n)
    stds = np.empty(n)
    for t in range(n):
        lo = max(0, t - window + 1)
        seg = x[lo : t + 1]
        means[t] = float(np.mean(seg))
        stds[t] = float(np.std(seg))
    return means, stds


def regime_survival(
    strategy_returns: np.ndarray,
    market_returns: np.ndarray,
    regimes: list[str],
    window: int = 20,
) -> RegimeResult:
    """Compute the strategy's mean net return within each requested market regime.

    Regimes are derived from the *market* (the traded asset), point-in-time:
      - bull / bear  : sign of the trailing-window mean market return,
      - high_vol / low_vol : trailing-window market vol above / below its own median.

    The strategy *survives* only if its mean net return is positive in **every** requested
    regime that actually occurs in the sample. A strategy that only works in bull-and-quiet
    markets (and bleeds in bear/high-vol) fails here — that is the point.
    """
    sr = np.asarray(strategy_returns, dtype=float)
    mr = np.asarray(market_returns, dtype=float)
    n = min(len(sr), len(mr))
    if n == 0:
        return RegimeResult(False, {}, {})
    sr, mr = sr[:n], mr[:n]

    trend, _ = _backward_window_stats(mr, window)
    _, vol = _backward_window_stats(mr, window)
    vol_median = float(np.median(vol))

    masks: dict[str, np.ndarray] = {
        "bull": trend > 0,
        "bear": trend < 0,
        "high_vol": vol > vol_median,
        "low_vol": vol <= vol_median,
    }

    per_regime: dict[str, float] = {}
    per_regime_n: dict[str, int] = {}
    survives = True

    for regime in regimes:
        mask = masks.get(regime)
        if mask is None:
            continue
        count = int(np.sum(mask))
        per_regime_n[regime] = count
        if count == 0:
            # Regime never occurs in this sample → cannot judge survival on it; skip.
            per_regime[regime] = 0.0
            continue
        mean_ret = float(np.mean(sr[mask]))
        per_regime[regime] = mean_ret
        if mean_ret <= 0.0:
            survives = False

    return RegimeResult(survives, per_regime, per_regime_n)


@dataclass(frozen=True)
class BootstrapResult:
    total_return: dict[str, float]  # percentile label -> value (p05/p50/p95)
    sharpe: dict[str, float]
    max_drawdown: dict[str, float]
    prob_negative: float  # fraction of resampled paths with negative total return
    n_boot: int


def _stationary_bootstrap_indices(
    n: int, avg_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis–Romano stationary bootstrap index sequence of length `n`.

    Resamples in geometrically-distributed blocks (mean length `avg_block`) so serial
    dependence in the return stream is preserved — a plain iid bootstrap would destroy the
    autocorrelation that drives drawdowns.
    """
    p = 1.0 / max(avg_block, 1.0)
    out = np.empty(n, dtype=np.int64)
    idx = int(rng.integers(0, n))
    for i in range(n):
        out[i] = idx
        if rng.random() < p:
            idx = int(rng.integers(0, n))  # start a new block
        else:
            idx = (idx + 1) % n  # continue the block (wrap around)
    return out


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / running_max
    return float(np.min(dd))


def bootstrap_distribution(
    returns: np.ndarray,
    n_boot: int = 1000,
    avg_block: float | None = None,
    seed: int = 0,
) -> BootstrapResult:
    """Resample the trade/return sequence to get a *distribution* of outcomes, not one path.

    Returns p05/p50/p95 of total return, Sharpe and max drawdown across `n_boot` stationary
    bootstrap resamples, plus the probability of a losing path. Seeded → reproducible.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n == 0:
        zero = {"p05": 0.0, "p50": 0.0, "p95": 0.0}
        return BootstrapResult(dict(zero), dict(zero), dict(zero), 0.0, 0)

    if avg_block is None:
        # Heuristic average block length ~ n**(1/3) (Politis–Romano scale), at least 1.
        avg_block = max(1.0, float(n) ** (1.0 / 3.0))

    rng = np.random.default_rng(seed)

    totals = np.empty(n_boot)
    sharpes = np.empty(n_boot)
    mdds = np.empty(n_boot)

    for b in range(n_boot):
        idx = _stationary_bootstrap_indices(n, avg_block, rng)
        sample = r[idx]
        totals[b] = float(np.prod(1.0 + sample) - 1.0)
        std = float(np.std(sample))
        sharpes[b] = float(np.mean(sample) / std) if std > 0 else 0.0
        mdds[b] = _max_drawdown(sample)

    def pct(a: np.ndarray) -> dict[str, float]:
        return {
            "p05": float(np.percentile(a, 5)),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
        }

    return BootstrapResult(
        total_return=pct(totals),
        sharpe=pct(sharpes),
        max_drawdown=pct(mdds),
        prob_negative=float(np.mean(totals < 0.0)),
        n_boot=n_boot,
    )
