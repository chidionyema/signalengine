import numpy as np
import scipy.stats as stats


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
