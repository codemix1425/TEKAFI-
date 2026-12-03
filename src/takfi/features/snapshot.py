"""Prediction-time snapshots built from OBSERVED tables only.

One row per customer per 6-hour boundary t inside a cycle (t > cycle start). A record counts
only if record_available_at <= t, and its balance is the balance after that period. Nothing
here may read truth tables: build_snapshots does not even receive them.
"""
import numpy as np
import pandas as pd

PERIOD_NS = 6 * 3600 * 10**9
DAY_NS = 24 * 3600 * 10**9
WINDOWS = {"1d": 4, "3d": 12, "7d": 28}  # periods
MAX_LOOKBACK = 60  # periods searched for the latest arrived record (15 days)


def _ns(series: pd.Series) -> np.ndarray:
    """datetime -> int64 ns; missing -> int64 max (never available)."""
    out = series.astype("datetime64[ns]").to_numpy().astype("int64")
    out[series.isna().to_numpy()] = np.iinfo("int64").max
    return out


def _customer_snapshots(rec: pd.DataFrame, cyc: pd.DataFrame, grants: pd.DataFrame) -> dict:
    rec = rec.sort_values("period_start")
    start = _ns(rec.period_start)
    avail = _ns(rec.record_available_at)
    cycle = rec.cycle_index.to_numpy()
    used = (rec.general_used_mb.astype("float64").fillna(np.nan).to_numpy(),
            rec.social_used_mb.astype("float64").to_numpy())
    bal = (rec.general_balance_mb.astype("float64").to_numpy(), rec.social_balance_mb.astype("float64").to_numpy())
    n = len(rec)

    cyc = cyc.set_index("cycle_index")
    c_start = _ns(cyc.loc[cycle, "cycle_start"].reset_index(drop=True))
    c_renew = _ns(cyc.loc[cycle, "renewal_date"].reset_index(drop=True))
    snap = np.nonzero(start > c_start)[0]  # t = start of period s, not the first one of a cycle
    t = start[snap]

    # latest record of the same cycle that has arrived by t
    latest = np.full(len(snap), -1)
    for k in range(1, MAX_LOOKBACK + 1):
        j = snap - k
        ok = (latest == -1) & (j >= 0)
        jj = np.where(ok, j, 0)
        ok &= (cycle[jj] == cycle[snap]) & (avail[jj] <= t)
        latest[ok] = jj[ok]

    g_start, g_exp = _ns(grants.starts_at), _ns(grants.expires_at)
    g_init = grants.initial_mb.astype("float64").to_numpy()  # NaN = unlimited
    g_kind = grants.kind.to_numpy()
    g_addon = (grants.source == "addon").to_numpy()
    feats = {"t": t, "cycle_index": cycle[snap], "hours_left": (c_renew[snap] - t) / 3.6e12,
             "hours_since_cycle_start": (t - c_start[snap]) / 3.6e12, "has_record": latest >= 0}
    for i, kind in enumerate(("general", "social")):
        mask = g_kind == kind
        active = mask[None, :] & (g_start[None, :] <= t[:, None]) & (g_exp[None, :] > t[:, None])
        unlimited = (active & np.isnan(g_init)[None, :]).any(axis=1)
        granted = np.where(active, np.nan_to_num(g_init)[None, :], 0).sum(axis=1)
        # add-ons bought after the latest record are not in its balance yet
        ref = np.where(latest >= 0, start[np.maximum(latest, 0)], np.iinfo("int64").min)
        new_addons = np.where(active & g_addon[None, :] & (g_start[None, :] > ref[:, None]),
                              np.nan_to_num(g_init)[None, :], 0).sum(axis=1)
        rec_bal = np.where(latest >= 0, bal[i][np.maximum(latest, 0)], np.nan)
        est = np.where(latest >= 0, rec_bal + new_addons, granted)
        feats[f"{kind}_unlimited"] = unlimited
        feats[f"{kind}_granted_mb"] = np.where(unlimited, np.nan, granted)
        feats[f"{kind}_balance_est_mb"] = np.where(unlimited, np.nan, est)

    for name, w in WINDOWS.items():
        for i, kind in enumerate(("general", "social")):
            total = np.zeros(len(snap))
            count = np.zeros(len(snap))
            for k in range(1, w + 1):
                j = snap - k
                jj = np.maximum(j, 0)
                ok = (j >= 0) & (avail[jj] <= t) & ~np.isnan(used[i][jj])
                total += np.where(ok, used[i][jj], 0)
                count += ok
            feats[f"{kind}_avg_{name}_mb"] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
            if i == 0:
                feats[f"seen_periods_{name}"] = count
    feats["pending_periods_1d"] = WINDOWS["1d"] - feats["seen_periods_1d"]
    return feats


def build_snapshots(observed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """observed: the model-facing tables (usage_records, billing_cycles, allowance_grants, ...)."""
    rec = observed["usage_records"]
    cyc = observed["billing_cycles"]
    grants = observed["allowance_grants"]
    by_rec = dict(tuple(rec.groupby("customer_id", sort=False)))
    by_cyc = dict(tuple(cyc.groupby("customer_id", sort=False)))
    by_grant = dict(tuple(grants.groupby("customer_id", sort=False)))
    parts = []
    for cid, r in by_rec.items():
        f = _customer_snapshots(r, by_cyc[cid], by_grant[cid])
        df = pd.DataFrame(f)
        df.insert(0, "customer_id", cid)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["t"] = pd.to_datetime(out["t"])
    return out
