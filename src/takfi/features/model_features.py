"""Model features on top of the snapshots. Observed data + public knowledge only.

Same availability rule as snapshot.py: at time t a record counts only if record_available_at <= t.
Public knowledge used: the plan catalog (sizes) and the CALENDAR (event names and dates, read from
generator.yaml). The effect sizes in generator.yaml (multipliers) are never read: the model must
learn them from data (criterion 55).

Features are grouped so each group can be removed for an ablation study.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from takfi import catalog
from takfi.features.snapshot import _ns
from takfi.generator.config import CONFIG_DIR
from takfi.models.baselines import projection_score

HIST_PERIODS = 112  # 28 days of 6-hour periods
PREV_PERIODS = 124  # longest cycle (31 days) of periods
WEEKEND = (4, 5)    # Friday, Saturday
OPERATORS = {"stc": 0, "mobily": 1, "zain": 2}

GROUPS = {
    "base": ["hours_left", "hours_since_cycle_start", "has_record", "seen_periods_1d", "seen_periods_3d",
             "seen_periods_7d", "pending_periods_1d", "general_avg_1d_mb", "general_avg_3d_mb", "general_avg_7d_mb",
             "social_avg_1d_mb", "social_avg_3d_mb", "social_avg_7d_mb", "social_unlimited", "operator_code",
             "cycle_days"],
    "changepoint": ["ratio_1d_7d", "ratio_3d_prev11d", "cusum_up_3d", "cusum_down_3d", "cusum_up_7d",
                    "social_share_shift"],
    "seasonality": ["hour_of_day", "day_of_week", "weekend_share_left", "in_event_now", "event_share_left",
                    "shared_event_ahead", "customer_weekend_ratio"],
    "personalization": ["general_avg_14d_mb", "social_avg_14d_mb", "general_avg_28d_mb", "social_avg_28d_mb",
                        "daily_cv_14d", "prev_used_share_general", "prev_exhausted", "cycles_seen", "tenure_days"],
    "balance": ["general_balance_est_mb", "social_balance_est_mb", "general_granted_mb", "social_granted_mb",
                "general_left_share", "social_left_share", "proj_3d", "proj_7d"],
}
ALL_FEATURES = [f for g in GROUPS.values() for f in g]

# P1 candidate groups (version C). Every one is computed from records arrived by t, grants and
# purchases started by t, and debits arrived by t; ALL_FEATURES (versions A and B) is unchanged.
P1_GROUPS = {
    # how stale the picture is: the balance only comes with a record, so its age = the record's age
    "freshness": ["hours_since_latest_record", "pending_in_cycle", "oldest_pending_hours", "pending_before_latest"],
    # where the balance sits and when part of it disappears before renewal
    "composition": ["general_plan_left_est_mb", "general_addon_left_est_mb", "expiring_before_renewal_mb",
                    "hours_to_next_expiry", "hours_since_last_purchase", "addons_this_cycle"],
    # the customer's own time-of-day and day-of-week profile for what comes next
    "pattern": ["slot_ratio_now", "dow_ratio_next24h"],
    # direction, spread and persistence of recent usage
    "dynamics": ["trend_7d", "trend_14d", "daily_cv_7d", "period_cv_7d", "acf1_daily_14d"],
    # how much usable history there is
    "quality_cold": ["valid_share_28d", "overdue_records_7d", "censored_days_28d", "history_days_full"],
    # change detection for general and social separately (the base group mixes them)
    "changepoint_split": ["ratio_3d_prev11d_general", "ratio_3d_prev11d_social", "cusum_up_3d_general",
                          "cusum_up_3d_social", "cusum_down_3d_general", "cusum_down_3d_social"],
}
P1_FEATURES = [f for g in P1_GROUPS.values() for f in g]
FEATURES_C = ALL_FEATURES + P1_FEATURES
OVERDUE_H = 24  # a record not arrived 24 h after its period ended (median delay ~8 h)


def load_calendar() -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp]], list[tuple[str, pd.Timestamp]]]:
    """Names and dates only."""
    cfg = yaml.safe_load((CONFIG_DIR / "generator.yaml").read_text(encoding="utf-8"))
    ts = lambda d: pd.Timestamp(d if not isinstance(d, datetime) else d)
    events = [(e["name"], ts(e["start"]), ts(e["end"]) + pd.Timedelta(days=1)) for e in cfg["calendar_events"]]
    shared = [(e["name"], ts(e["date"])) for e in cfg["shared_events"]]
    return events, shared


def _nanmean(x: np.ndarray, axis: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        n = (~np.isnan(x)).sum(axis=axis)
        return np.where(n > 0, np.nansum(x, axis=axis) / np.maximum(n, 1), np.nan)


def _div(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _cusum(days: np.ndarray, recent: int, ref: slice, k: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Tabular CUSUM of the last `recent` days (oldest first) against the reference days."""
    m = _nanmean(days[:, ref], 1)
    sd = np.sqrt(_nanmean((days[:, ref] - m[:, None]) ** 2, 1))
    sd = np.fmax(sd, 0.1 * np.nan_to_num(m) + 1.0)
    up = np.zeros(len(days))
    down = np.zeros(len(days))
    for b in range(recent - 1, -1, -1):
        z = np.nan_to_num((days[:, b] - m) / sd)
        up = np.maximum(0, up + z - k)
        down = np.maximum(0, down - z - k)
    return np.where(np.isnan(m), np.nan, up), np.where(np.isnan(m), np.nan, down)


def _customer_history(rec: pd.DataFrame, t_ns: np.ndarray, plan_general_mb: float) -> dict:
    rec = rec.sort_values("period_start")
    start = _ns(rec.period_start)
    avail = _ns(rec.record_available_at)
    cycle = rec.cycle_index.to_numpy()
    g = rec.general_used_mb.astype("float64").to_numpy()
    s = rec.social_used_mb.astype("float64").to_numpy()
    bal = rec.general_balance_mb.astype("float64").to_numpy()
    wd = pd.to_datetime(start).day_of_week.to_numpy()
    snap = np.searchsorted(start, t_ns)  # snapshot t = start of period snap
    n = len(start)

    k = np.arange(1, HIST_PERIODS + 1)
    j = snap[:, None] - k[None, :]
    jc = np.clip(j, 0, n - 1)
    ok = (j >= 0) & (avail[jc] <= t_ns[:, None])
    hg = np.where(ok, g[jc], np.nan)
    hs = np.where(ok, s[jc], np.nan)
    ht = hg + hs

    out = {
        "general_avg_14d_mb": _nanmean(hg[:, :56], 1), "social_avg_14d_mb": _nanmean(hs[:, :56], 1),
        "general_avg_28d_mb": _nanmean(hg, 1), "social_avg_28d_mb": _nanmean(hs, 1),
    }
    # day blocks, newest first: mean of the arrived periods x 4
    days = _nanmean(ht.reshape(len(snap), HIST_PERIODS // 4, 4), 2) * 4
    out["daily_cv_14d"] = _div(np.sqrt(_nanmean((days[:, :14] - _nanmean(days[:, :14], 1)[:, None]) ** 2, 1)),
                               _nanmean(days[:, :14], 1))
    out["ratio_1d_7d"] = _div(days[:, 0], _nanmean(days[:, :7], 1))
    out["ratio_3d_prev11d"] = _div(_nanmean(days[:, :3], 1), _nanmean(days[:, 3:14], 1))
    out["cusum_up_3d"], out["cusum_down_3d"] = _cusum(days, 3, slice(3, 14))
    out["cusum_up_7d"], _ = _cusum(days, 7, slice(7, 28))
    share = lambda a, b: _div(np.nansum(a, 1), np.nansum(a, 1) + np.nansum(b, 1))
    out["social_share_shift"] = share(hs[:, :12], hg[:, :12]) - share(hs[:, 12:56], hg[:, 12:56])

    # ---- P1 groups ----
    days_n = len(snap)
    per_day = lambda x: x.reshape(days_n, HIST_PERIODS // 4, 4)
    dg, ds = _nanmean(per_day(hg), 2) * 4, _nanmean(per_day(hs), 2) * 4
    full = (~np.isnan(per_day(ht))).all(axis=2)  # day blocks with all 4 periods arrived
    mean_p = _nanmean(ht, 1)
    out["slot_ratio_now"] = _div(_nanmean(ht[:, 3::4], 1), mean_p)  # k = 4, 8, ...: same time of day as t
    out["dow_ratio_next24h"] = _div(_nanmean(days[:, [6, 13, 20, 27]], 1), _nanmean(days, 1))  # same weekday as the next 24 h
    x = -np.arange(HIST_PERIODS // 4, dtype=float)  # day position, newest = 0

    def slope(n: int) -> np.ndarray:
        y = days[:, :n]
        ok_ = ~np.isnan(y)
        cnt = ok_.sum(1)
        xm = np.where(ok_, x[None, :n], np.nan)
        mx, my = _nanmean(xm, 1), _nanmean(y, 1)
        cov = np.nansum((xm - mx[:, None]) * (y - my[:, None]), 1)
        var = np.nansum((xm - mx[:, None]) ** 2, 1)
        return np.where(cnt >= 3, _div(_div(cov, var), my), np.nan)  # share of the mean per day
    out["trend_7d"], out["trend_14d"] = slope(7), slope(14)
    d7 = days[:, :7]
    out["daily_cv_7d"] = _div(np.sqrt(_nanmean((d7 - _nanmean(d7, 1)[:, None]) ** 2, 1)), _nanmean(d7, 1))
    p28 = ht[:, :28]
    out["period_cv_7d"] = _div(np.sqrt(_nanmean((p28 - _nanmean(p28, 1)[:, None]) ** 2, 1)), _nanmean(p28, 1))
    a, b = days[:, 0:13], days[:, 1:14]  # lag-1 pairs over 14 days
    pair = ~np.isnan(a) & ~np.isnan(b)
    am, bm = _nanmean(np.where(pair, a, np.nan), 1), _nanmean(np.where(pair, b, np.nan), 1)
    num = np.nansum(np.where(pair, (a - am[:, None]) * (b - bm[:, None]), 0), 1)
    den = np.sqrt(np.nansum(np.where(pair, (a - am[:, None]) ** 2, 0), 1) * np.nansum(np.where(pair, (b - bm[:, None]) ** 2, 0), 1))
    out["acf1_daily_14d"] = np.where(pair.sum(1) >= 5, _div(num, den), np.nan)
    out["valid_share_28d"] = (~np.isnan(ht)).mean(1)
    p_end = start[jc] + 6 * 3600 * 10**9
    overdue = (j >= 0) & ~ok & (t_ns[:, None] - p_end >= OVERDUE_H * 3600 * 10**9)
    out["overdue_records_7d"] = overdue[:, :28].sum(1).astype(float)
    zero = np.where(ok, bal[jc], np.nan) == 0
    out["censored_days_28d"] = zero.reshape(days_n, HIST_PERIODS // 4, 4).any(axis=2).sum(1).astype(float)
    out["history_days_full"] = full.sum(1).astype(float)
    for kind, dk in (("general", dg), ("social", ds)):
        out[f"ratio_3d_prev11d_{kind}"] = _div(_nanmean(dk[:, :3], 1), _nanmean(dk[:, 3:14], 1))
        out[f"cusum_up_3d_{kind}"], out[f"cusum_down_3d_{kind}"] = _cusum(dk, 3, slice(3, 14))

    weekend = np.isin(wd[jc], WEEKEND)
    out["customer_weekend_ratio"] = _div(_nanmean(np.where(weekend, ht, np.nan), 1),
                                         _nanmean(np.where(~weekend, ht, np.nan), 1))

    # previous cycle, only what had arrived by t
    first = {c: int(np.argmax(cycle == c)) for c in np.unique(cycle)}
    c_now = cycle[snap]
    p0 = np.array([first.get(c - 1, -1) for c in c_now])
    p1 = np.array([first[c] for c in c_now])
    jp = p0[:, None] + np.arange(PREV_PERIODS)[None, :]
    jpc = np.clip(jp, 0, n - 1)
    okp = (p0[:, None] >= 0) & (jp < p1[:, None]) & (avail[jpc] <= t_ns[:, None])
    seen = okp & ~np.isnan(g[jpc])
    out["prev_used_share_general"] = np.where(p0 >= 0, np.where(seen, g[jpc], 0).sum(1) / plan_general_mb, np.nan)
    out["prev_exhausted"] = np.where(p0 >= 0, (okp & (bal[jpc] == 0)).any(1).astype(float), np.nan)
    out["cycles_seen"] = (c_now - 1).astype(float)
    return out


def _calendar_features(t: pd.Series, hours_left: pd.Series) -> dict:
    events, shared = load_calendar()
    t = pd.to_datetime(t)
    end = t + pd.to_timedelta(hours_left, unit="h")
    out = {"hour_of_day": t.dt.hour.to_numpy(float), "day_of_week": t.dt.day_of_week.to_numpy(float)}
    now = np.zeros(len(t), dtype=bool)
    overlap = np.zeros(len(t))
    for _, a, b in events:
        now |= ((t >= a) & (t < b)).to_numpy()
        lo = np.maximum(t.to_numpy(), np.datetime64(a))
        hi = np.minimum(end.to_numpy(), np.datetime64(b))
        overlap += np.clip((hi - lo) / np.timedelta64(1, "h"), 0, None)
    out["in_event_now"] = now.astype(float)
    out["event_share_left"] = _div(overlap, hours_left.to_numpy())
    ahead = np.zeros(len(t), dtype=bool)
    for _, d in shared:
        ahead |= ((t <= d) & (end > d)).to_numpy()
    out["shared_event_ahead"] = ahead.astype(float)
    days_left = np.ceil(hours_left.to_numpy() / 24).astype(int)
    wd0 = t.dt.day_of_week.to_numpy()
    wk = np.zeros(len(t))
    for d in range(32):
        wk += (d < days_left) & np.isin((wd0 + d) % 7, WEEKEND)
    out["weekend_share_left"] = _div(wk, days_left)
    return out


def build_features(snaps: pd.DataFrame, observed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """snaps from build_snapshots; observed = the model-facing tables. Returns snaps + features."""
    cats = catalog.load_all()
    subs = observed["subscriptions"].merge(observed["customers"], on="customer_id")
    plan = {r.customer_id: cats[r.operator].plans[r.plan_id] for r in subs.itertuples()}
    out = snaps.copy()
    hist = {}
    by_rec = dict(tuple(observed["usage_records"].groupby("customer_id", sort=False)))
    for cid, idx in out.groupby("customer_id", sort=False).indices.items():
        h = _customer_history(by_rec[cid], _ns(out.t.iloc[idx]), plan[cid].general_mb)
        for name, v in h.items():
            hist.setdefault(name, np.full(len(out), np.nan))[idx] = v
    for name, v in hist.items():
        out[name] = v
    for name, v in _calendar_features(out.t, out.hours_left).items():
        out[name] = v

    first_start = observed["billing_cycles"].groupby("customer_id").cycle_start.min()
    since = (out.t - out.customer_id.map(first_start)).dt.total_seconds() / 86400
    out["tenure_days"] = out.customer_id.map(subs.set_index("customer_id").tenure_days_at_start).astype(float) + since
    out["operator_code"] = out.customer_id.map(subs.set_index("customer_id").operator).map(OPERATORS).astype(float)
    out["cycle_days"] = out.customer_id.map({c: p.cycle_days for c, p in plan.items()}).astype(float)
    out["general_left_share"] = _div(out.general_balance_est_mb, out.general_granted_mb)
    out["social_left_share"] = _div(out.social_balance_est_mb, out.social_granted_mb)
    fallback = out.customer_id.map({c: p.social_fallback_to_general for c, p in plan.items()})
    out["proj_3d"] = np.where(fallback, projection_score(out, "3d", True), projection_score(out, "3d", False))
    out["proj_7d"] = np.where(fallback, projection_score(out, "7d", True), projection_score(out, "7d", False))
    for col in ("has_record", "social_unlimited"):
        out[col] = out[col].astype(float)
    cols = [c for c in FEATURES_C if c in out.columns]  # P1 snapshot columns exist with the current snapshot.py
    out[cols] = (out[cols].astype("float64").replace([np.inf, -np.inf], np.nan).clip(-1e9, 1e9).astype("float32"))
    return out


def next_period_targets(snaps: pd.DataFrame, usage_records: pd.DataFrame, fallback: pd.Series) -> pd.DataFrame:
    """Usage in the NEXT 6 hours (the period starting at t), from the observed record of that period.

    - A missing record gives NaN, never 0: no target. A true zero-usage record gives 0.
    - The values are usage CATEGORIES: social_used_mb is the social demand that was served,
      including what overflowed into general data; general_used_mb is general demand only
      (see engine.consume). Feeding them back to the engine as demand does not double count.
    - Uncensored (served == demand), judged from the balances AFTER the period:
        general: general balance > 0 (general demand is drawn first, so it was fully served)
        social:  social unlimited, or social balance > 0, or (fallback and general balance > 0)
      A balance of exactly 0 counts as censored: it may have stopped the usage.
    fallback: per snapshot, whether the customer's plan lets social overflow into general.
    """
    r = usage_records[["customer_id", "period_start", "general_used_mb", "social_used_mb",
                       "general_balance_mb", "social_balance_mb"]].rename(columns={"period_start": "t"})
    m = snaps[["customer_id", "t", "social_unlimited"]].merge(r, on=["customer_id", "t"], how="left", validate="one_to_one")
    g = m.general_used_mb.astype("float64")
    s = m.social_used_mb.astype("float64")
    bal_g = m.general_balance_mb.astype("float64")
    bal_s = m.social_balance_mb.astype("float64")
    fb = fallback.to_numpy(dtype=bool)
    out = pd.DataFrame(index=snaps.index)
    out["general_next_mb"] = g.to_numpy()
    out["social_next_mb"] = s.to_numpy()
    out["general_next_ok"] = (g.notna() & (bal_g > 0)).to_numpy()
    out["social_next_ok"] = (s.notna() & (m.social_unlimited.astype(bool) | (bal_s > 0) | (fb & (bal_g > 0)))).to_numpy()
    return out
