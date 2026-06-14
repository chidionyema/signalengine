import datetime

import polars as pl

from signal_engine.features.numeric import calculate_momentum, calculate_realized_volatility


def test_feature_lookahead_prevention():
    """T-LOOK (extended): appending future bars does not change the feature value at as_of=t."""
    # Create base data up to day 3
    df_base = pl.DataFrame(
        {
            "timestamp_utc": [
                datetime.datetime(2021, 1, 1),
                datetime.datetime(2021, 1, 2),
                datetime.datetime(2021, 1, 3),
            ],
            "close": [100.0, 110.0, 121.0],
        }
    )

    # Calculate features as of day 3
    as_of_day3 = datetime.datetime(2021, 1, 3)
    mom_base = calculate_momentum(df_base, lookback_days=2, as_of=as_of_day3)
    vol_base = calculate_realized_volatility(df_base, window_days=2, as_of=as_of_day3)

    # The value of momentum on day 3 (Close at day 3 / Close at day 1) - 1
    # 121.0 / 100.0 - 1 = 0.21
    val_mom_day3 = mom_base.filter(pl.col("timestamp_utc") == as_of_day3)["momentum_2d"][0]
    assert abs(val_mom_day3 - 0.21) < 1e-9

    val_vol_day3 = vol_base.filter(pl.col("timestamp_utc") == as_of_day3)["realized_vol_2d"][0]

    # Now create future data (day 4)
    df_future = pl.DataFrame(
        {
            "timestamp_utc": [
                datetime.datetime(2021, 1, 1),
                datetime.datetime(2021, 1, 2),
                datetime.datetime(2021, 1, 3),
                datetime.datetime(2021, 1, 4),  # Future
            ],
            "close": [100.0, 110.0, 121.0, 133.1],
        }
    )

    # Calculate features using future data, but with as_of = day 3
    mom_future = calculate_momentum(df_future, lookback_days=2, as_of=as_of_day3)
    vol_future = calculate_realized_volatility(df_future, window_days=2, as_of=as_of_day3)

    # Verify values on day 3 have NOT changed despite future data existing in the input DF
    val_mom_day3_future = mom_future.filter(pl.col("timestamp_utc") == as_of_day3)["momentum_2d"][
        0
    ]
    val_vol_day3_future = vol_future.filter(pl.col("timestamp_utc") == as_of_day3)[
        "realized_vol_2d"
    ][0]

    assert val_mom_day3 == val_mom_day3_future
    assert val_vol_day3 == val_vol_day3_future

    # Verify future row (day 4) is completely missing from the result
    assert (
        as_of_day3
        not in mom_future.filter(pl.col("timestamp_utc") > as_of_day3)["timestamp_utc"].to_list()
    )
    assert len(mom_future) == 3
