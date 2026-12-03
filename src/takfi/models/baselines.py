"""Reference methods the model must beat. Each returns a boolean alert per snapshot."""
import numpy as np
import pandas as pd

PERIODS_PER_HOUR = 1 / 6


def alert_80(snaps: pd.DataFrame, threshold: float = 0.8) -> pd.Series:
    """Traditional: alert once 80% of any limited allowance is used (by the latest balance seen)."""
    alert = np.zeros(len(snaps), dtype=bool)
    for kind in ("general", "social"):
        granted = snaps[f"{kind}_granted_mb"]
        used_share = 1 - snaps[f"{kind}_balance_est_mb"] / granted
        alert |= (granted > 0).to_numpy() & (used_share >= threshold).fillna(False).to_numpy()
    return pd.Series(alert, index=snaps.index, name="alert_80")


def moving_average(snaps: pd.DataFrame, window: str = "3d") -> pd.Series:
    """Project the average of the last 3 days (records seen so far) to renewal; alert if it does
    not fit. Social overflow may use general data; general never uses social."""
    periods_left = snaps.hours_left * PERIODS_PER_HOUR
    need_g = snaps[f"general_avg_{window}_mb"].fillna(0) * periods_left
    need_s = snaps[f"social_avg_{window}_mb"].fillna(0) * periods_left
    bal_g = snaps.general_balance_est_mb
    bal_s = snaps.social_balance_est_mb
    short_general = need_g > bal_g
    social_limited = ~snaps.social_unlimited
    short_total = social_limited & (need_g + need_s > bal_g + bal_s.fillna(0))
    return (short_general | short_total).rename(f"moving_average_{window}")


BASELINES = {"alert_80": alert_80, "moving_average_3d": moving_average}
