from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.stats as stats

from signal_engine.validation.robustness import _stationary_bootstrap_indices


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    variance_trials: float,
    skew: float,
    kurtosis: float,
    n_samples: int,
) -> float:
    """
    Computes the Deflated Sharpe Ratio (DSR).
    Returns the probability (0 to 1) that the observed Sharpe is statistically significant
    after correcting for multiple testing (n_trials) and non-normal returns.
    """
    if n_trials <= 1:
        sr0 = 0.0
    else:
        # Standard Bailey / López de Prado approximation for expected maximum Sharpe
        emc = 0.5772156649  # Euler-Mascheroni constant
        z = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z_e = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0 = np.sqrt(variance_trials) * ((1.0 - emc) * z + emc * z_e)

    # Denominator representing the standard deviation of the Sharpe Ratio estimate
    # Var(SR) = (1 - skew * SR + (kurtosis - 1) / 4 * SR^2) / (T - 1)
    variance_sr = (
        1.0 - skew * observed_sharpe + ((kurtosis - 1.0) / 4.0) * (observed_sharpe**2)
    ) / (n_samples - 1)

    # If the variance is very small or negative (due to numerical precision),
    # cap it at a small positive number
    variance_sr = max(variance_sr, 1e-8)

    denom = np.sqrt(variance_sr)

    z_stat = (observed_sharpe - sr0) / denom
    return float(stats.norm.cdf(z_stat))


def min_track_record_length(
    sharpe_target: float,
    sharpe_ref: float,
    skew: float,
    kurtosis: float,
    confidence_level: float = 0.95,
) -> float:
    """
    Minimum track record length (MinTRL) required for the observed Sharpe (sharpe_target)
    to be statistically significantly higher than the benchmark Sharpe (sharpe_ref)
    at the given confidence level.
    """
    z_alpha = stats.norm.ppf(confidence_level)
    numerator = 1.0 - skew * sharpe_target + ((kurtosis - 1.0) / 4.0) * (sharpe_target**2)
    denominator = (sharpe_target - sharpe_ref) ** 2

    if denominator == 0:
        return float("inf")

    return 1.0 + (z_alpha**2) * (numerator / denominator)


@dataclass(frozen=True)
class SPAResult:
    rc_pvalue: float  # White's Reality Check p-value (conservative)
    spa_pvalue: float  # Hansen's SPA_c p-value (consistent; >= power than RC)
    best_model: int  # index of the model with the largest studentized statistic
    best_statistic: float  # the observed SPA test statistic
    n_models: int
    n_obs: int


def reality_check_spa(
    performance: np.ndarray,
    benchmark: np.ndarray | float = 0.0,
    n_boot: int = 1000,
    avg_block: float | None = None,
    seed: int = 0,
) -> SPAResult:
    """White's Reality Check (2000) and Hansen's SPA (2005) for data-snooping.

    The defence against "many strategies x params = a lucky winner": given the performance
    of *every* model that was tried, test the null that the best of them does not truly beat
    the benchmark once the size of the search is accounted for. A naive per-model t-test on
    the ex-post best model rejects far too often; these tests do not.

    `performance` is shape (n_obs, n_models) of per-period returns (or any performance
    measure). `benchmark` is the per-period benchmark return (scalar or length-n_obs array;
    default 0.0 = "does the model make money net"). Both p-values are bootstrap estimates and
    are reproducible for a fixed `seed`.

    Mechanism: White's RC recenters every model by its own mean, so hopeless models inflate
    the null distribution → conservative. Hansen's SPA_c drops models whose studentized mean
    falls below -sqrt(2 log log n) from the recentering, so the critical value is not bloated
    by models that never had a chance → uniformly more powerful (spa_pvalue <= rc_pvalue).
    """
    perf = np.asarray(performance, dtype=float)
    if perf.ndim == 1:
        perf = perf.reshape(-1, 1)
    n, ell = perf.shape

    bench = np.asarray(benchmark, dtype=float)
    if bench.ndim == 0:
        d = perf - float(bench)
    else:
        d = perf - bench.reshape(-1, 1)

    if n < 2 or ell == 0:
        return SPAResult(1.0, 1.0, 0, 0.0, ell, n)

    if avg_block is None:
        avg_block = max(1.0, float(n) ** (1.0 / 3.0))

    sqrt_n = np.sqrt(n)
    fbar = d.mean(axis=0)  # observed mean differential per model

    rng = np.random.default_rng(seed)

    # One bootstrap pass over the SAME resamples for RC, omega and SPA.
    boot_means = np.empty((n_boot, ell))
    for b in range(n_boot):
        idx = _stationary_bootstrap_indices(n, avg_block, rng)
        boot_means[b] = d[idx].mean(axis=0)

    # omega_k = std of sqrt(n)*fbar_k, estimated from the bootstrap spread of the mean.
    omega = sqrt_n * boot_means.std(axis=0)
    omega = np.maximum(omega, 1e-12)

    # --- White's Reality Check (not studentized) ---
    t_rc_obs = float(np.max(sqrt_n * fbar))
    v_rc = np.max(sqrt_n * (boot_means - fbar), axis=1)
    rc_pvalue = float(np.mean(v_rc > t_rc_obs))

    # --- Hansen's SPA_c (studentized + consistent recentering) ---
    t_studentized = sqrt_n * fbar / omega
    t_spa_obs = float(max(0.0, np.max(t_studentized)))

    # Consistent recentering: drop models whose studentized mean is below the threshold.
    threshold = -np.sqrt(2.0 * np.log(np.log(max(n, 3))))
    g = np.where(t_studentized >= threshold, fbar, 0.0)

    v_spa = np.maximum(
        0.0, np.max(sqrt_n * (boot_means - g) / omega, axis=1)
    )
    spa_pvalue = float(np.mean(v_spa > t_spa_obs))

    return SPAResult(
        rc_pvalue=rc_pvalue,
        spa_pvalue=spa_pvalue,
        best_model=int(np.argmax(t_studentized)),
        best_statistic=t_spa_obs,
        n_models=ell,
        n_obs=n,
    )
