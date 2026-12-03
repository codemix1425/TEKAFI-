"""Reference methods the model must beat.

Each method has a continuous risk SCORE per snapshot, and the classic rule is that score above a
fixed threshold. Sweeping the threshold gives the method's Precision-Recall curve, so the model
can be compared at the same recall or the same false-alert rate, not only at one fixed rule.
"""
import numpy as np
import pandas as pd

PERIODS_PER_HOUR = 1 / 6


def usage_share_score(snaps: pd.DataFrame, fallback: bool = True) -> pd.Series:
    """Highest used share among the limited allowances (latest balance seen). 0.8 = the 80% rule."""
    score = np.zeros(len(snaps))
    for kind in ("general", "social"):
        granted = snaps[f"{kind}_granted_mb"]
        used_share = (1 - snaps[f"{kind}_balance_est_mb"] / granted).where(granted > 0)
        score = np.fmax(score, used_share.fillna(0).to_numpy())
    return pd.Series(score, index=snaps.index, name="usage_share")


def _ratio(need: pd.Series, have: pd.Series) -> np.ndarray:
    need, have = need.to_numpy(dtype=float), have.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(have > 0, need / have, np.where(need > 0, np.inf, 0.0))
    return np.nan_to_num(r, nan=0.0)


def projection_score(snaps: pd.DataFrame, window: str = "3d", fallback: bool = True) -> pd.Series:
    """Projected need until renewal / balance left, from the average of the last 3 days.
    Above 1 = does not fit. General never uses social. With fallback, social overflow may use
    general data (check the total); without it, a limited social quota must fit on its own."""
    periods_left = snaps.hours_left * PERIODS_PER_HOUR
    need_g = snaps[f"general_avg_{window}_mb"].fillna(0) * periods_left
    need_s = snaps[f"social_avg_{window}_mb"].fillna(0) * periods_left
    bal_g = snaps.general_balance_est_mb
    bal_s = snaps.social_balance_est_mb.fillna(0)
    r_general = _ratio(need_g, bal_g)
    other = _ratio(need_g + need_s, bal_g + bal_s) if fallback else _ratio(need_s, bal_s)
    r_social = np.where(snaps.social_unlimited.to_numpy(), 0.0, other)
    return pd.Series(np.fmax(r_general, r_social), index=snaps.index, name=f"projection_{window}")


def alert_80(snaps: pd.DataFrame, threshold: float = 0.8, fallback: bool = True) -> pd.Series:
    """Traditional: alert once 80% of any limited allowance is used."""
    return (usage_share_score(snaps) >= threshold).rename("alert_80")


def moving_average(snaps: pd.DataFrame, window: str = "3d", fallback: bool = True) -> pd.Series:
    """Alert when the 3-day average, projected to renewal, does not fit the balance."""
    return (projection_score(snaps, window, fallback) > 1).rename(f"moving_average_{window}")


BASELINES = {"alert_80": alert_80, "moving_average_3d": moving_average}
# score function and the threshold grid swept for the PR curve
SCORES = {
    "alert_80": (usage_share_score, np.round(np.arange(0.40, 0.995, 0.025), 3)),
    "moving_average_3d": (projection_score, np.round(np.concatenate([np.arange(0.5, 2.0, 0.05), np.arange(2.0, 6.01, 0.25)]), 3)),
}
