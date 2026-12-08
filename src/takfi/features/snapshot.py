"""Prediction-time snapshots built from OBSERVED tables only.

One row per customer per 6-hour boundary t inside a cycle (t > cycle start). A record counts
only if record_available_at <= t, and its balance is the balance after that period. Nothing
here may read truth tables: build_snapshots does not even receive them.

Balance at t = balance of the latest arrived record
             - what was left in grants that were in that balance but expired by t
             + add-ons that started after that record.
What was left in an expired grant = initial - its debits known at t. When an OLDER record is still
late (it arrived after a newer one), its debits are unknown but the newer balance already includes
them: the unseen amount (sum of the known grant balances minus the recorded balance) is assigned
to the grants in the engine's own drawing order (public operator rule), so nothing is deducted
twice and the expired grant is not over-subtracted.

Also (P1, data freshness and balance composition, all known at t):
- hours_since_latest_record, pending_in_cycle, oldest_pending_hours, pending_before_latest
- general_plan_left_est_mb, general_addon_left_est_mb, expiring_before_renewal_mb,
  hours_to_next_expiry, hours_since_last_purchase, addons_this_cycle
"""
import numpy as np
import pandas as pd

PERIOD_NS = 6 * 3600 * 10**9
DAY_NS = 24 * 3600 * 10**9
WINDOWS = {"1d": 4, "3d": 12, "7d": 28}  # periods
MAX_LOOKBACK = 60  # periods searched for the latest arrived record (15 days)
NEVER = np.iinfo("int64").max


def _ns(series: pd.Series) -> np.ndarray:
    """datetime -> int64 ns; missing -> int64 max (never available)."""
    out = series.astype("datetime64[ns]").to_numpy().astype("int64")
    out[series.isna().to_numpy()] = NEVER
    return out


def _draw_rank(source: np.ndarray, expires: np.ndarray, plan_first: bool) -> np.ndarray:
    """Engine order (engine.Wallet._draw): carry, then plan / add-ons per operator rule, nearest
    expiry first inside a source. Returns the position of each grant in that order."""
    order = {"carry": 0, "plan": 1, "addon": 2} if plan_first else {"carry": 0, "addon": 1, "plan": 2}
    key = np.array([order.get(s, 3) for s in source], dtype=np.int64)
    return np.lexsort((expires, key)).argsort()


def _known_used(g_id, debits, upto, t) -> np.ndarray:
    """(rows x grants) MB debited from each grant in periods starting <= upto[row], as known at t[row]."""
    out = np.zeros((len(t), len(g_id)))
    if debits is None or len(debits) == 0:
        return out
    d_grant = debits.grant_id.to_numpy()
    d_start, d_avail = _ns(debits.period_start), _ns(debits.record_available_at)
    d_mb = debits.mb.to_numpy(dtype="float64")
    for k, gid in enumerate(g_id):
        m = d_grant == gid
        if m.any():
            out[:, k] = ((d_start[m][None, :] <= upto[:, None]) & (d_avail[m][None, :] <= t[:, None])) @ d_mb[m]
    return out


def _customer_snapshots(rec: pd.DataFrame, cyc: pd.DataFrame, grants: pd.DataFrame,
                        debits: pd.DataFrame | None = None, plan_first: bool = True) -> dict:
    rec = rec.sort_values("period_start")
    start = _ns(rec.period_start)
    avail = _ns(rec.record_available_at)
    cycle = rec.cycle_index.to_numpy()
    used = (rec.general_used_mb.astype("float64").fillna(np.nan).to_numpy(),
            rec.social_used_mb.astype("float64").to_numpy())
    bal = (rec.general_balance_mb.astype("float64").to_numpy(), rec.social_balance_mb.astype("float64").to_numpy())

    cyc = cyc.set_index("cycle_index")
    c_start = _ns(cyc.loc[cycle, "cycle_start"].reset_index(drop=True))
    c_renew = _ns(cyc.loc[cycle, "renewal_date"].reset_index(drop=True))
    snap = np.nonzero(start > c_start)[0]  # t = start of period s, not the first one of a cycle
    t = start[snap]

    # latest record of the same cycle that has arrived by t; older records of the cycle still late
    latest = np.full(len(snap), -1)
    late_before = np.zeros(len(snap))
    for k in range(1, MAX_LOOKBACK + 1):
        j = snap - k
        jj = np.maximum(j, 0)
        same = (j >= 0) & (cycle[jj] == cycle[snap])
        arrived = same & (avail[jj] <= t)
        late_before += (latest >= 0) & same & ~arrived  # not arrived yet (late or lost: unknown at t)
        ok = (latest == -1) & arrived
        latest[ok] = jj[ok]

    g_start, g_exp = _ns(grants.starts_at), _ns(grants.expires_at)
    g_init = grants.initial_mb.astype("float64").to_numpy()  # NaN = unlimited
    g_kind = grants.kind.to_numpy()
    g_src = grants.source.to_numpy()
    g_addon = g_src == "addon"
    g_id = grants.grant_id.to_numpy()
    rank = _draw_rank(g_src, g_exp, plan_first)
    ref = np.where(latest >= 0, start[np.maximum(latest, 0)], np.iinfo("int64").min)
    renew_t = c_renew[snap]
    feats = {"t": t, "cycle_index": cycle[snap], "hours_left": (renew_t - t) / 3.6e12,
             "hours_since_cycle_start": (t - c_start[snap]) / 3.6e12, "has_record": latest >= 0}
    used_now = _known_used(g_id, debits, t - 1, t)  # every known debit before t (for active grants)
    left_now = np.maximum(np.nan_to_num(g_init)[None, :] - used_now, 0)
    for i, kind in enumerate(("general", "social")):
        mask = g_kind == kind
        active = mask[None, :] & (g_start[None, :] <= t[:, None]) & (g_exp[None, :] > t[:, None])
        unlimited = (active & np.isnan(g_init)[None, :]).any(axis=1)
        granted = np.where(active, np.nan_to_num(g_init)[None, :], 0).sum(axis=1)
        # add-ons bought after the latest record are not in its balance yet
        new_addons = np.where(active & g_addon[None, :] & (g_start[None, :] > ref[:, None]),
                              np.nan_to_num(g_init)[None, :], 0).sum(axis=1)
        rec_bal = np.where(latest >= 0, bal[i][np.maximum(latest, 0)], np.nan)
        expired_left = _expired_left(mask, g_start, g_exp, g_init, g_id, rank, debits, ref, t, rec_bal, start, avail)
        est = np.where(latest >= 0, np.maximum(rec_bal - expired_left, 0) + new_addons, granted)
        feats[f"{kind}_unlimited"] = unlimited
        feats[f"{kind}_granted_mb"] = np.where(unlimited, np.nan, granted)
        feats[f"{kind}_balance_est_mb"] = np.where(unlimited, np.nan, est)
        if kind == "general":
            fin = active & ~np.isnan(g_init)[None, :]
            feats["general_plan_left_est_mb"] = np.where(fin & ~g_addon[None, :], left_now, 0).sum(axis=1)
            feats["general_addon_left_est_mb"] = np.where(fin & g_addon[None, :], left_now, 0).sum(axis=1)

    # balance composition, known at t: grants already started (purchases are known at once)
    fin_active = (g_start[None, :] <= t[:, None]) & (g_exp[None, :] > t[:, None]) & ~np.isnan(g_init)[None, :]
    expiring = fin_active & (g_exp[None, :] < renew_t[:, None])
    feats["expiring_before_renewal_mb"] = np.where(expiring, left_now, 0).sum(axis=1)
    addon_active = fin_active & g_addon[None, :]
    to_exp = np.where(addon_active, (g_exp[None, :] - t[:, None]) / 3.6e12, np.inf).min(axis=1)
    feats["hours_to_next_expiry"] = np.where(np.isfinite(to_exp), to_exp, np.nan)
    bought = g_addon[None, :] & (g_start[None, :] <= t[:, None])
    last_buy = np.where(bought, g_start[None, :], np.iinfo("int64").min).max(axis=1)
    feats["hours_since_last_purchase"] = np.where(bought.any(axis=1), (t - last_buy) / 3.6e12, np.nan)
    # one purchase can hold a general and a social grant: count distinct start times
    sc = np.sort(np.where(bought & (g_start[None, :] >= c_start[snap][:, None]), g_start[None, :], -1), axis=1)
    new_start = (sc >= 0) & np.concatenate([np.ones((len(sc), 1), bool), sc[:, 1:] != sc[:, :-1]], axis=1)
    feats["addons_this_cycle"] = new_start.sum(axis=1).astype(float)

    # data freshness
    feats["hours_since_latest_record"] = np.where(latest >= 0, (t - start[np.maximum(latest, 0)] - PERIOD_NS) / 3.6e12, np.nan)
    in_cycle = (start[None, :] >= c_start[snap][:, None]) & (start[None, :] < t[:, None])
    pend = in_cycle & (avail[None, :] > t[:, None])
    feats["pending_in_cycle"] = pend.sum(axis=1).astype(float)
    oldest = np.where(pend, start[None, :], NEVER).min(axis=1)
    feats["oldest_pending_hours"] = np.where(pend.any(axis=1), (t - oldest) / 3.6e12, 0.0)
    feats["pending_before_latest"] = late_before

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


def _expired_left(kind_mask, g_start, g_exp, g_init, g_id, rank, debits, ref, t, rec_bal,
                  r_start=None, r_avail=None) -> np.ndarray:
    """Per snapshot: MB still left at the latest record (start `ref`) in grants of this kind that
    were valid then (start <= ref < expiry) and expired by t.
    left = initial - debits of periods up to the record known at t; if older records are still
    missing (late or lost), the recorded balance is lower than the sum of those known lefts, and
    the difference (consumption not seen yet) is taken, in the engine's drawing order, only from
    grants that were valid during a missing period (r_start / r_avail: the customer's records)."""
    out = np.zeros(len(t))
    cand = np.flatnonzero(kind_mask & ~np.isnan(g_init))
    if debits is None or len(cand) == 0:
        return out
    at_ref = (g_start[cand][None, :] <= ref[:, None]) & (ref[:, None] < g_exp[cand][None, :])
    gone = at_ref & (g_exp[cand][None, :] <= t[:, None])
    rows = np.flatnonzero(gone.any(axis=1))
    if len(rows) == 0:
        return out
    left = np.maximum(g_init[cand][None, :] - _known_used(g_id[cand], debits, ref[rows], t[rows]), 0)
    left = np.where(at_ref[rows], left, 0.0)
    unseen = np.nan_to_num(np.maximum(left.sum(axis=1) - rec_bal[rows], 0))
    may = np.ones_like(left, dtype=bool)  # grants that can hold the unseen consumption
    if r_start is not None:
        miss = (r_start[None, :] <= ref[rows, None]) & (r_avail[None, :] > t[rows, None])  # rows x records
        valid_then = (g_start[cand][:, None] <= r_start[None, :]) & (r_start[None, :] < g_exp[cand][:, None])  # grants x records
        may = (miss.astype(np.int32) @ valid_then.T.astype(np.int32)) > 0
    left_may = np.where(may, left, 0.0)
    for k in np.argsort(rank[cand]):  # drawing order
        take = np.minimum(unseen, left_may[:, k])
        left[:, k] -= take
        unseen -= take
    out[rows] = np.where(gone[rows], left, 0).sum(axis=1)
    return out


def build_snapshots(observed: dict[str, pd.DataFrame], plan_first: dict | None = None) -> pd.DataFrame:
    """observed: the model-facing tables (usage_records, billing_cycles, allowance_grants, ...).
    plan_first: customer -> the operator's plan_before_addons rule (public; default True)."""
    rec = observed["usage_records"]
    cyc = observed["billing_cycles"]
    grants = observed["allowance_grants"]
    by_rec = dict(tuple(rec.groupby("customer_id", sort=False)))
    by_cyc = dict(tuple(cyc.groupby("customer_id", sort=False)))
    by_grant = dict(tuple(grants.groupby("customer_id", sort=False)))
    debits = observed.get("allowance_debits")
    by_debit = dict(tuple(debits.groupby("customer_id", sort=False))) if debits is not None else {}
    plan_first = plan_first or {}
    parts = []
    for cid, r in by_rec.items():
        f = _customer_snapshots(r, by_cyc[cid], by_grant[cid], by_debit.get(cid), plan_first.get(cid, True))
        df = pd.DataFrame(f)
        df.insert(0, "customer_id", cid)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["t"] = pd.to_datetime(out["t"])
    return out
