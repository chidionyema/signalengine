import numpy as np

# Daily bars -> annualized Sharpe. The SAME factor must be used to DE-annualize a
# Sharpe before feeding it to the Deflated Sharpe Ratio, whose formula expects a
# per-observation Sharpe and applies its own sqrt(n_samples-1) time scaling.
ANN_FACTOR = float(np.sqrt(365.25))


def compute_metrics(returns: np.ndarray, costs: np.ndarray | None = None) -> dict[str, float]:
    """
    Computes standard performance metrics for a sequence of returns.
    Net-of-cost enforcement is handled by subtracting the costs if provided.
    """
    if len(returns) == 0:
        return {"sharpe": 0.0, "hit_rate": 0.0, "max_dd": 0.0, "n_trades": 0.0}

    if costs is not None:
        net_returns = returns - costs
    else:
        net_returns = returns

    mean_ret = np.mean(net_returns)
    std_ret = np.std(net_returns)

    sharpe = 0.0
    if std_ret > 0:
        sharpe = (mean_ret / std_ret) * ANN_FACTOR

    # Hit Rate (proportion of periods with positive net return)
    wins = np.sum(net_returns > 0)
    hit_rate = float(wins / len(net_returns)) if len(net_returns) > 0 else 0.0

    # Max Drawdown
    cum_returns = np.cumprod(1 + net_returns)
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = (cum_returns - running_max) / running_max
    max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    return {
        "sharpe": float(sharpe),
        "hit_rate": hit_rate,
        "max_dd": max_dd,
        "n_trades": float(len(net_returns)),  # Proxy for number of periods with exposure
    }
