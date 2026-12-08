"""Monte Carlo of future demand, run through the real allowance engine.

At snapshot time t for one customer:
1. Wallet at t from OBSERVED data: every grant active at t (plan, carry-over, add-ons with their
   own expiry) minus the debits whose record had arrived by t.
2. Periods of the current cycle that already happened but whose record has not arrived (late or
   lost) are simulated too, at their own timestamps, with every grant that was valid at that time
   (an add-on that expired after a pending period still serves it), and with demand drawn from the
   same time of day. Then every period until renewal. Shortage is counted from t on only (what
   already happened cannot be changed, and the truth replay also starts at t).
3. Demand paths: PAIRED block bootstrap of the customer's own last 28 days. A day = the 4 periods
   starting at the same hour as t (hour-of-day pattern stays aligned); general and social of the
   same period are drawn together (their dependence is kept); blocks of 3 consecutive days keep
   day-to-day persistence. Only fully observed, uncensored days are used.
   Which days, and how often, depends on the strategy (STRATEGIES): a window of the last 3/7/14/28
   days, recency weights, the days after a detected change, or the adaptive regime rule.
4. Cold start (fewer than MIN_VALID_DAYS own days): blocks from comparable TRAIN customers on the
   same plan (nearest usage level, days before t only), see DonorPool.
5. Each path goes through engine.Wallet.consume. A path that does not exhaust before renewal is
   reported as "no exhaustion" (hours = inf), never forced into a date.
Everything uses only what is known at t.

Reference for evaluation (simulation only): behavioral_replay recomputes the customer's reaction
to the balance (intent -> rationing -> demand) for every policy, instead of replaying the demand
recorded under the historical purchases.
"""
import copy
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from takfi.catalog import UNLIMITED_MB, Plan
from takfi.engine import SOCIAL, Wallet
from takfi.engine.allowance import Grant

HIST_DAYS = 28
BLOCK_DAYS = 3
MIN_VALID_DAYS = 3
H = pd.Timedelta(hours=6)
DAY = pd.Timedelta(days=1)
STRATEGIES = ("window28", "window14", "window7", "window3", "recency", "changepoint", "adaptive")
BASELINE = "window28"          # the plain paired block bootstrap
RECENCY_HALF_LIFE_DAYS = 7
# change detection, fixed in advance (not tuned): Welch t on log daily totals, best single split
CHANGE_T = 3.0
CHANGE_MIN_PRE, CHANGE_MIN_POST = 3, 2
CHANGE_MIN_RATIO = 1.25        # and the level must move by at least 25%
SHIFT_MIN_POST_DAYS = 5        # adaptive: at least this many days after the change = settled shift
DONORS_K = 25                  # cold start: nearest comparable customers by usage level


@dataclass
class Paths:
    exhaust_hours: np.ndarray  # per path, hours from t to the start of the exhausting period; inf = none
    deficit_mb: np.ndarray     # per path, demand not covered from t until renewal
    demand_mb: np.ndarray      # per path, total demand from t until renewal (general + social)
    history_days: int
    source: str = "own"        # "own" history or "donors" (cold start)
    regime: str = "stable"

    @property
    def p_exhaust(self) -> float:
        return float(np.isfinite(self.exhaust_hours).mean())

    def quantile_hours(self, q: float) -> float:
        """Quantile of the exhaustion time, inf when that share of paths never exhausts."""
        return float(np.quantile(self.exhaust_hours, q, method="inverted_cdf"))


def record_ok(rec: pd.DataFrame, fallback: bool) -> np.ndarray:
    """Record exists and its demand was fully served (same rule as next_period_targets)."""
    g, s = rec.general_used_mb, rec.social_used_mb
    bg = rec.general_balance_mb.astype("float64")
    bs = rec.social_balance_mb.astype("float64")
    social_ok = bs.isna() | (bs > 0) | (fallback & (bg > 0))  # NaN balance = unlimited social
    return (g.notna() & s.notna() & (bg > 0) & social_ok).to_numpy()


def history_days(rec: pd.DataFrame, t: pd.Timestamp, fallback: bool) -> tuple[np.ndarray, np.ndarray]:
    """Last 28 days before t, oldest first: demand (days, 4, 2) and validity (days,)."""
    rec = rec.sort_values("period_start")
    idx = pd.DatetimeIndex(rec.period_start)
    pos = {ts: i for i, ts in enumerate(idx)}
    ok = record_ok(rec, fallback) & (rec.record_available_at <= t).fillna(False).to_numpy()
    g = rec.general_used_mb.astype("float64").to_numpy()
    s = rec.social_used_mb.astype("float64").to_numpy()
    days = np.full((HIST_DAYS, 4, 2), np.nan)
    valid = np.zeros(HIST_DAYS, dtype=bool)
    for d in range(HIST_DAYS):  # d = 0 is the oldest day
        first = t - (HIST_DAYS - d) * 4 * H
        ii = [pos.get(first + k * H) for k in range(4)]
        if all(i is not None and ok[i] for i in ii):
            days[d, :, 0] = g[ii]
            days[d, :, 1] = s[ii]
            valid[d] = True
    return days, valid


def observed_level(rec: pd.DataFrame, t: pd.Timestamp, fallback: bool) -> float | None:
    """MB per day from the valid periods of the last 28 days (even when whole days are missing)."""
    r = rec[(rec.period_start >= t - HIST_DAYS * DAY) & (rec.period_start < t)]
    ok = record_ok(r, fallback) & (r.record_available_at <= t).fillna(False).to_numpy()
    if ok.sum() < 2:
        return None
    return float((r.general_used_mb.to_numpy()[ok] + r.social_used_mb.to_numpy()[ok]).mean() * 4)


# ------------------------------------------------------------------ which history days to draw
def detect_change(days: np.ndarray, valid: np.ndarray) -> tuple[int | None, float]:
    """Best single split of the valid days' log totals (Welch t) among splits whose level moves by
    at least CHANGE_MIN_RATIO. Returns (day index where the new level starts, |t|), or (None, |t|)
    when |t| < CHANGE_T."""
    idx = np.flatnonzero(valid)
    if len(idx) < CHANGE_MIN_PRE + CHANGE_MIN_POST:
        return None, 0.0
    x = np.log1p(np.nansum(days[idx], axis=(1, 2)))
    best, best_t = None, 0.0
    for k in range(CHANGE_MIN_PRE, len(x) - CHANGE_MIN_POST + 1):
        a, b = x[:k], x[k:]
        se = np.sqrt(a.var(ddof=1) / len(a) + (b.var(ddof=1) if len(b) > 1 else 0) / len(b) + 1e-4)
        diff = abs(b.mean() - a.mean())
        tt = diff / se
        if tt > best_t and diff >= np.log(CHANGE_MIN_RATIO):
            best, best_t = int(idx[k]), float(tt)
    return (best, best_t) if best_t >= CHANGE_T else (None, best_t)


def day_weights(days: np.ndarray, valid: np.ndarray, strategy: str) -> tuple[np.ndarray, str]:
    """Sampling weight of each history day (0 = not used) and the regime label."""
    w = valid.astype(float)
    age = np.arange(HIST_DAYS)[::-1]  # 0 = yesterday
    if strategy.startswith("window"):  # the most recent W VALID days (the last day often has not arrived yet)
        rank_from_end = np.cumsum(valid[::-1])[::-1]
        win = valid & (rank_from_end <= int(strategy[6:]))
        return win.astype(float), "window"
    if strategy == "recency":
        return w * 0.5 ** (age / RECENCY_HALF_LIFE_DAYS), "recency"
    if strategy not in ("changepoint", "adaptive"):
        raise ValueError(strategy)
    start, _ = detect_change(days, valid)
    if start is None:
        return w, "stable"
    post = valid & (np.arange(HIST_DAYS) >= start)
    pre = valid & ~post
    if strategy == "changepoint":
        return (post.astype(float), "shift") if post.sum() >= MIN_VALID_DAYS else (w, "uncertain")
    if post.sum() >= SHIFT_MIN_POST_DAYS:  # settled shift: the new level only
        return post.astype(float), "shift"
    # recent or possibly temporary change: half the weight on the new days, half on the old ones
    return 0.5 * post / post.sum() + 0.5 * pre / max(pre.sum(), 1), "uncertain"


def sample_paths(days: np.ndarray, valid: np.ndarray, n_periods: int, n_sims: int,
                 rng: np.random.Generator, weights: np.ndarray | None = None) -> np.ndarray | None:
    """(n_sims, n_periods, 2) demand starting at t's hour, or None with too little history.
    A block of consecutive days can be drawn when all its days have weight > 0; its probability is
    proportional to the mean weight of its days."""
    w = valid.astype(float) if weights is None else np.where(valid, weights, 0.0)
    if (w > 0).sum() < MIN_VALID_DAYS or n_periods <= 0:
        return None
    for length in (BLOCK_DAYS, 1):
        starts = np.array([i for i in range(len(w) - length + 1) if (w[i:i + length] > 0).all()])
        if len(starts):
            break
    p = np.array([w[i:i + length].mean() for i in starts])
    n_blocks = -(-n_periods // (4 * length))
    pick = rng.choice(starts, size=(n_sims, n_blocks), p=p / p.sum())
    day_idx = (pick[:, :, None] + np.arange(length)[None, None, :]).reshape(n_sims, -1)
    return days[day_idx].reshape(n_sims, -1, 2)[:, :n_periods]


# ------------------------------------------------------------------ cold start
@dataclass
class DonorPool:
    """Calendar days (4 periods from 00:00) of TRAIN customers, sorted by customer and day."""
    customer: np.ndarray
    plan: np.ndarray
    day: np.ndarray        # datetime64 day start
    avail: np.ndarray      # datetime64: when the last record of the day arrived (NaT = missing)
    demand: np.ndarray     # (n, 4, 2) float32
    valid: np.ndarray      # fully observed and uncensored
    consec: np.ndarray = field(default=None)  # day i starts a run of BLOCK_DAYS consecutive days

    def __post_init__(self):
        n, L = len(self.day), BLOCK_DAYS
        c = np.zeros(n, dtype=bool)
        if n >= L:
            same = self.customer[L - 1:] == self.customer[:n - L + 1]
            gap = (self.day[L - 1:] - self.day[:n - L + 1]) == np.timedelta64(L - 1, "D")
            c[:n - L + 1] = same & gap
        self.consec = c


def build_donor_pool(usage_records: pd.DataFrame, plan_of: dict, fallback_of: dict) -> DonorPool:
    r = usage_records[usage_records.customer_id.isin(plan_of)].copy()
    r["day"] = r.period_start.dt.floor("D")
    r["slot"] = r.period_start.dt.hour // 6
    ok = np.zeros(len(r), dtype=bool)
    for fb in (True, False):
        m = r.customer_id.map(fallback_of).eq(fb).to_numpy()
        ok[m] = record_ok(r[m], fb)
    r["ok"] = ok & r.record_available_at.notna().to_numpy()
    r = r.sort_values(["customer_id", "day", "slot"])
    g = r.groupby(["customer_id", "day"], sort=True)
    full = g.slot.transform("size").eq(4)
    r = r[full]
    g = r.groupby(["customer_id", "day"], sort=True)
    keys = g.size().index
    demand = np.stack([r.general_used_mb.to_numpy(dtype=np.float32).reshape(-1, 4),
                       r.social_used_mb.to_numpy(dtype=np.float32).reshape(-1, 4)], axis=-1)
    cust = keys.get_level_values(0).to_numpy()
    return DonorPool(customer=cust, plan=pd.Series(cust).map(plan_of).to_numpy(),
                     day=keys.get_level_values(1).to_numpy(), avail=g.record_available_at.max().to_numpy(),
                     demand=demand, valid=g.ok.all().to_numpy())


def donor_paths(pool: DonorPool, plan_id: str, t: pd.Timestamp, level: float | None, n_periods: int,
                n_sims: int, rng: np.random.Generator, exclude: str | None = None) -> tuple[np.ndarray, int, np.ndarray] | None:
    """Blocks of days from the DONORS_K same-plan train customers whose usage level (median day,
    last 28 days before t) is closest to the customer's own observed level (all of them when the
    level is unknown). Only days that ended and arrived before t."""
    t64 = np.datetime64(t)
    elig = (pool.plan == plan_id) & pool.valid & (pool.day >= t64 - np.timedelta64(HIST_DAYS, "D")) \
        & (pool.day + np.timedelta64(1, "D") <= t64) & (pool.avail <= t64)
    if exclude is not None:
        elig &= pool.customer != exclude
    idx = np.flatnonzero(elig)
    if len(idx) < MIN_VALID_DAYS:
        return None
    tot = pool.demand[idx].sum(axis=(1, 2))
    lv = pd.Series(tot).groupby(pool.customer[idx]).median()
    if level is not None and len(lv) > DONORS_K:
        lv = lv.iloc[np.argsort(np.abs(np.log1p(lv.to_numpy()) - np.log1p(level)))[:DONORS_K]]
    chosen = np.isin(pool.customer, lv.index.to_numpy()) & elig
    run = chosen.copy()
    for k in range(1, BLOCK_DAYS):
        run[:-k] &= chosen[k:]
    run[len(run) - BLOCK_DAYS + 1:] = False
    starts, length = np.flatnonzero(run & pool.consec), BLOCK_DAYS
    if len(starts) == 0:
        starts, length = np.flatnonzero(chosen), 1
    offset = t.hour // 6
    n_blocks = -(-(n_periods + offset) // (4 * length))
    pick = rng.choice(starts, size=(n_sims, n_blocks))
    day_idx = (pick[:, :, None] + np.arange(length)[None, None, :]).reshape(n_sims, -1)
    paths = pool.demand[day_idx].astype(float).reshape(n_sims, -1, 2)
    return paths[:, offset:offset + n_periods], int(len(lv)), np.flatnonzero(chosen)


# ------------------------------------------------------------------ wallet and engine runs
def wallet_at(plan: Plan, grants: pd.DataFrame, debits: pd.DataFrame, t: pd.Timestamp,
              arrived_only: bool = True, since: pd.Timestamp | None = None) -> Wallet:
    """Grants started by t and still valid at `since` (default t), with what is left of them.
    since = the first pending period, so grants that served it but expired before t are kept (the
    engine only draws from a grant while it is valid). arrived_only=True: only debits whose record
    had arrived by t (real time). False: every debit before t (exact, for the truth replay)."""
    w = Wallet(social_fallback=plan.social_fallback_to_general, plan_before_addons=plan.plan_before_addons,
               operator=plan.operator)
    d = debits[debits.period_start < t]
    if arrived_only:
        d = d[(d.record_available_at <= t).fillna(False)]
    used = d.groupby("grant_id").mb.sum()
    since = t if since is None else min(since, t)
    for g in grants.itertuples(index=False):
        if not (g.starts_at <= t and since < g.expires_at):
            continue
        initial = UNLIMITED_MB if pd.isna(g.initial_mb) else int(g.initial_mb)
        left = max(initial - int(used.get(g.grant_id, 0)), 0)
        w.grants.append(Grant(g.grant_id, g.source, g.kind, left, g.starts_at.to_pydatetime(), g.expires_at.to_pydatetime()))
    return w


def pending_periods(rec: pd.DataFrame, cycle_start: pd.Timestamp, t: pd.Timestamp) -> list[pd.Timestamp]:
    """Periods of this cycle before t whose record had not arrived by t (late or lost)."""
    r = rec[(rec.period_start >= cycle_start) & (rec.period_start < t)]
    late = ~(r.record_available_at <= t).fillna(False)
    return list(r.period_start[late])


def counts_social(wallet: Wallet) -> bool:
    """An empty social quota is a shortage only without fallback AND when the plan has a limited
    social quota (a plan with no social quota starts at 0: that is not an event)."""
    return (not wallet.social_fallback) and any(g.kind == SOCIAL for g in wallet.grants)


def _exhausted(r, count_social: bool) -> bool:
    return r.general_balance_mb == 0 or (count_social and r.social_balance_mb == 0)


def run_paths(wallet: Wallet, times: list[datetime], paths: np.ndarray, t: pd.Timestamp,
              purchases: tuple = (), reduce: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Every path through the engine. times: the start of each simulated period (pending first).
    purchases: add-ons bought at t. reduce: share of FUTURE demand the customer gives up.
    Returns (exhaustion hours, shortage from t on) per path."""
    n_sims = paths.shape[0]
    exhaust = np.full(n_sims, np.inf)
    deficit = np.zeros(n_sims)
    count_social = counts_social(wallet)
    t0 = t.to_pydatetime()
    for k in range(n_sims):
        w = copy.deepcopy(wallet)
        for addon in purchases:
            w.add_addon(addon, t0)
        for p, start in enumerate(times):
            f = (1 - reduce) if start >= t0 else 1.0
            r = w.consume(start, int(round(paths[k, p, 0] * f)), int(round(paths[k, p, 1] * f)))
            if start >= t0:
                deficit[k] += r.deficit_mb
            if np.isinf(exhaust[k]) and _exhausted(r, count_social):
                exhaust[k] = max((start - t0).total_seconds() / 3600, 0.0)
    return exhaust, deficit


@dataclass
class Context:
    plan: Plan
    wallet: Wallet
    days: np.ndarray
    valid: np.ndarray
    pending: list
    future: list
    level: float | None

    @property
    def times(self) -> list[datetime]:
        return [x.to_pydatetime() for x in self.pending + self.future]


def prepare(plan: Plan, rec: pd.DataFrame, grants: pd.DataFrame, debits: pd.DataFrame,
            cycle_start: pd.Timestamp, renewal: pd.Timestamp, t: pd.Timestamp) -> Context:
    fb = plan.social_fallback_to_general
    days, valid = history_days(rec, t, fb)
    pending = pending_periods(rec, cycle_start, t)
    since = min(pending) if pending else t
    return Context(plan, wallet_at(plan, grants, debits, t, since=since), days, valid, pending,
                   list(pd.date_range(t, renewal - H, freq="6h")), observed_level(rec, t, fb))


def _pending_own(ctx: "Context", w: np.ndarray, n_sims: int, rng: np.random.Generator, t: pd.Timestamp) -> np.ndarray:
    """Demand of each pending period: a history day drawn with the strategy's weights, at the same
    time of day (history day k, slot j starts at t + j*6h modulo 24h)."""
    out = np.zeros((n_sims, len(ctx.pending), 2))
    days = np.flatnonzero(w > 0)
    p = w[days] / w[days].sum()
    for i, ts in enumerate(ctx.pending):
        slot = int(((ts - t) // H) % 4)
        out[:, i] = ctx.days[rng.choice(days, size=n_sims, p=p), slot]
    return out


def draw(ctx: "Context", strategy: str, n_sims: int, rng: np.random.Generator, t: pd.Timestamp,
         pool: "DonorPool | None" = None, exclude: str | None = None) -> tuple[np.ndarray, str, str, int] | None:
    """Paths (pending periods first, then the future from t) for one strategy: own history, or donors
    when it is too short. Returns (paths, source, regime, number of history days or donors)."""
    nf = len(ctx.future)
    if ctx.valid.sum() >= MIN_VALID_DAYS:
        w, regime = day_weights(ctx.days, ctx.valid, strategy)
        w = np.where(ctx.valid, w, 0.0)
        fut = sample_paths(ctx.days, ctx.valid, nf, n_sims, rng, w) if nf else np.zeros((n_sims, 0, 2))
        if fut is not None:
            return np.concatenate([_pending_own(ctx, w, n_sims, rng, t), fut], axis=1), "own", regime, int(ctx.valid.sum())
    if pool is None:
        return None
    d = donor_paths(pool, ctx.plan.plan_id, t, ctx.level, max(nf, 1), n_sims, rng, exclude)
    if d is None:
        return None
    fut, n, chosen = d
    pend = np.zeros((n_sims, len(ctx.pending), 2))
    for i, ts in enumerate(ctx.pending):  # a donor day at the same time of day
        pend[:, i] = pool.demand[rng.choice(chosen, size=n_sims), ts.hour // 6]
    return np.concatenate([pend, fut[:, :nf]], axis=1), "donors", "cold_start", n


def simulate_snapshot(plan: Plan, rec: pd.DataFrame, grants: pd.DataFrame, debits: pd.DataFrame,
                      cycle_start: pd.Timestamp, renewal: pd.Timestamp, t: pd.Timestamp, n_sims: int,
                      rng: np.random.Generator, strategy: str = BASELINE, pool: DonorPool | None = None,
                      exclude: str | None = None) -> Paths | None:
    ctx = prepare(plan, rec, grants, debits, cycle_start, renewal, t)
    d = draw(ctx, strategy, n_sims, rng, t, pool, exclude)
    if d is None:
        return None
    paths, source, regime, n = d
    exhaust, deficit = run_paths(ctx.wallet, ctx.times, paths, t)
    return Paths(exhaust, deficit, paths[:, len(ctx.pending):].sum(axis=(1, 2)), n, source, regime)


def truth_replay(plan: Plan, grants: pd.DataFrame, debits: pd.DataFrame, truth_periods: pd.DataFrame,
                 t: pd.Timestamp, renewal: pd.Timestamp, purchases: tuple = (), reduce: float = 0.0,
                 buy_on_exhaustion: tuple = ()) -> dict:
    """Simulation only: the true demand from t to renewal through the engine, from the exact wallet
    at t. purchases: bought at t. reduce: share of demand given up. buy_on_exhaustion: bought at the
    start of the period after the balance actually ran out (the 'wait' policy)."""
    w = wallet_at(plan, grants, debits, t, arrived_only=False)
    for addon in purchases:
        w.add_addon(addon, t.to_pydatetime())
    p = truth_periods[(truth_periods.period_start >= t) & (truth_periods.period_start < renewal)].sort_values("period_start")
    exhaust, deficit, paid_later = np.inf, 0, False
    count_social = counts_social(w)
    for r_ in p.itertuples(index=False):
        if buy_on_exhaustion and np.isfinite(exhaust) and not paid_later:
            for addon in buy_on_exhaustion:
                w.add_addon(addon, r_.period_start.to_pydatetime())
            paid_later = True
        r = w.consume(r_.period_start.to_pydatetime(), int(round(r_.general_demand_mb * (1 - reduce))),
                      int(round(r_.social_demand_mb * (1 - reduce))))
        deficit += r.deficit_mb
        if np.isinf(exhaust) and _exhausted(r, count_social):
            exhaust = (r_.period_start - t).total_seconds() / 3600
    return {"exhaust_hours": exhaust, "deficit_mb": deficit, "paid_later": paid_later,
            "demand_mb": float(p.general_demand_mb.sum() + p.social_demand_mb.sum()), "forecast": [
                (r_.period_start.to_pydatetime(), int(r_.general_demand_mb), int(r_.social_demand_mb)) for r_ in p.itertuples(index=False)]}


def behavioral_replay(plan: Plan, profile, grants: pd.DataFrame, debits: pd.DataFrame,
                      truth_periods: pd.DataFrame, t: pd.Timestamp, renewal: pd.Timestamp,
                      purchases: tuple = (), reduce: float = 0.0, buy_on_exhaustion: tuple = (),
                      scheduled: tuple = ()) -> dict:
    """Simulation only. Counterfactual reference that lets the customer react to each policy:
    from the exact wallet at t, every period recomputes the generator's rationing
    (cut = 1 - rationing * max(0, 1 - balance / (level * days_left))) and applies it to the
    customer's INTENT, so a purchase that raises the balance also raises demand, and a policy that
    buys nothing lets the customer ration as the balance falls.
    purchases: bought at t. reduce: share of intent given up (usage-reduction advice).
    buy_on_exhaustion: bought at the start of the period after the balance runs out (wait policy).
    scheduled: ((time, addon), ...) bought at given times; with the historical purchases it must
    reproduce the recorded path (up to the 1 MB rounding of the stored intent)."""
    w = wallet_at(plan, grants, debits, t, arrived_only=False)
    t0 = t.to_pydatetime()
    for addon in purchases:
        w.add_addon(addon, t0)
    unl = plan.social_gb is None
    level = float(profile["level_general_mb"]) + (0.0 if unl else float(profile["level_social_mb"]))
    rationing = float(profile["rationing"])
    todo = sorted(((pd.Timestamp(x).to_pydatetime(), a) for x, a in scheduled), key=lambda z: z[0])
    p = truth_periods[(truth_periods.period_start >= t) & (truth_periods.period_start < renewal)].sort_values("period_start")
    exhaust, deficit, paid_later, rationed = np.inf, 0, False, 0.0
    count_social = counts_social(w)
    demand, path = 0.0, []
    ren = renewal.to_pydatetime()
    for r_ in p.itertuples(index=False):
        start = r_.period_start.to_pydatetime()
        while todo and todo[0][0] <= start:
            when, addon = todo.pop(0)
            w.add_addon(addon, when)
        if buy_on_exhaustion and np.isfinite(exhaust) and not paid_later:
            for addon in buy_on_exhaustion:
                w.add_addon(addon, start)
            paid_later = True
        days_left = (ren - start).total_seconds() / 86400
        available = w.balance_mb("general", start) + (0 if unl else w.balance_mb(SOCIAL, start))
        ratio = available / (level * days_left) if level > 0 else np.inf
        cut = 1 - rationing * max(0.0, 1 - ratio)
        ig, is_ = r_.general_intent_mb * (1 - reduce), r_.social_intent_mb * (1 - reduce)
        dg, ds = int(round(ig * cut)), int(round(is_ * (1 if unl else cut)))
        r = w.consume(start, dg, ds)
        deficit += r.deficit_mb
        demand += dg + ds
        rationed += (ig + is_) - (dg + ds)
        path.append((start, dg, ds))
        if np.isinf(exhaust) and _exhausted(r, count_social):
            exhaust = (r_.period_start - t).total_seconds() / 3600
    return {"exhaust_hours": exhaust, "deficit_mb": deficit, "paid_later": paid_later, "demand_mb": demand,
            "rationed_mb": rationed, "forecast": path}
