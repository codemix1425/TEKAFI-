"""Cheapest way to reach the renewal date.

1. Daily budget: how much the customer can use per day without any purchase (checked with the
   engine, so data that expires before renewal only counts while it is valid).
2. If the expected usage continues: the cheapest add-on set (same operator, up to two
   add-ons bought now) that removes the deficit, checked by replaying the rules engine,
   so data type (general / social) and add-on validity are respected.

The forecast is an input. Today it can be a naive estimate; later the model's P50 / P90.

    uv run python -m takfi.decision.optimizer --case mob_75-B --day 15
"""
import argparse
import copy
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations_with_replacement

from takfi.catalog import UNLIMITED_MB, Catalog
from takfi.engine import GENERAL, SOCIAL, Wallet

Forecast = list[tuple[datetime, int, int]]  # (period_start, general_mb, social_mb)


@dataclass(frozen=True)
class Budget:
    days_left: float
    general_mb_per_day: int
    social_mb_per_day: int | None  # None = unlimited social
    note: str


@dataclass(frozen=True)
class Option:
    addon_ids: tuple[str, ...]
    cost_halala: int
    general_deficit_mb: int
    social_deficit_mb: int
    unused_addon_mb: int  # paid add-on data still unused at renewal

    @property
    def deficit_mb(self) -> int:
        return self.general_deficit_mb + self.social_deficit_mb


@dataclass(frozen=True)
class Recommendation:
    budget: Budget
    no_purchase: Option  # what happens if usage continues as forecast and nothing is bought
    best: Option | None  # cheapest full cover; None when no purchase is needed
    best_partial: Option | None  # when nothing covers fully: smallest deficit, then cheapest
    alternatives: tuple[Option, ...]  # next cheapest full covers


PERIOD = timedelta(hours=6)


def _max_uniform_mb(wallet: Wallet, t: datetime, renewal: datetime, kind: str) -> int:
    """Largest equal amount per 6-hour period, from t to renewal, that the engine serves without
    deficit: an add-on that expires before renewal only counts for the days it is valid.
    Social is checked on its own grants (no fallback), general with no social use."""
    starts = []
    s = t
    while s < renewal:
        starts.append(s)
        s += PERIOD
    hi = wallet.balance_mb(kind, t)
    if not starts or hi <= 0:
        return 0

    def ok(d: int) -> bool:
        w = copy.deepcopy(wallet)
        w.social_fallback = False
        for p in starts:
            r = w.consume(p, d if kind == GENERAL else 0, d if kind == SOCIAL else 0)
            if r.deficit_mb > 0:
                return False
        return True

    lo = 0  # ok(lo) is always true
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
    return lo


def daily_budget(wallet: Wallet, t: datetime, renewal: datetime) -> Budget:
    days_left = max((renewal - t).total_seconds() / 86400, 0.25)
    general = wallet.balance_mb(GENERAL, t)
    social = wallet.balance_mb(SOCIAL, t)
    unlimited_social = social >= UNLIMITED_MB // 2
    note = "السوشيال غير محدود" if unlimited_social else (
        "إذا خلص السوشيال يُخصم من العام" if wallet.social_fallback else "السوشيال لا ينتقل للعام")
    general_day = int(general / days_left) if general >= UNLIMITED_MB // 2 else         _max_uniform_mb(wallet, t, renewal, GENERAL) * 4
    return Budget(
        days_left=round(days_left, 2),
        general_mb_per_day=general_day,
        social_mb_per_day=None if unlimited_social else _max_uniform_mb(wallet, t, renewal, SOCIAL) * 4,
        note=note,
    )


def simulate(wallet: Wallet, forecast: Forecast, purchases: tuple, t: datetime) -> Option:
    w = copy.deepcopy(wallet)
    before = {g.grant_id for g in w.grants}
    for addon in purchases:
        w.add_addon(addon, t)
    deficit = {GENERAL: 0, SOCIAL: 0}
    for start, g, s in forecast:
        r = w.consume(start, g, s)
        deficit[GENERAL] += r.general_deficit_mb
        deficit[SOCIAL] += r.social_deficit_mb
    end = forecast[-1][0] if forecast else t
    unused = sum(g.remaining_mb for g in w.grants if g.grant_id not in before and g.active(end))
    return Option(
        addon_ids=tuple(a.addon_id for a in purchases),
        cost_halala=sum(a.price_halala for a in purchases),
        general_deficit_mb=deficit[GENERAL],
        social_deficit_mb=deficit[SOCIAL],
        unused_addon_mb=unused,
    )


def recommend(wallet: Wallet, catalog: Catalog, t: datetime, renewal: datetime,
              forecast: Forecast, max_addons: int = 2, n_alternatives: int = 2) -> Recommendation:
    if catalog.operator != wallet.operator:
        raise ValueError(f"catalog is {catalog.operator}, subscription is {wallet.operator}")
    forecast = [p for p in forecast if t <= p[0] < renewal]
    budget = daily_budget(wallet, t, renewal)
    baseline = simulate(wallet, forecast, (), t)
    if baseline.deficit_mb == 0:
        return Recommendation(budget, baseline, None, None, ())

    addons = sorted(catalog.addons.values(), key=lambda a: a.addon_id)
    options = [simulate(wallet, forecast, combo, t)
               for k in range(1, max_addons + 1)
               for combo in combinations_with_replacement(addons, k)]
    rank = lambda o: (o.cost_halala, len(o.addon_ids), o.unused_addon_mb)
    full = sorted((o for o in options if o.deficit_mb == 0), key=rank)
    if full:
        return Recommendation(budget, baseline, full[0], None, tuple(full[1:1 + n_alternatives]))
    partial = min(options, key=lambda o: (o.deficit_mb, o.cost_halala))
    return Recommendation(budget, baseline, None, partial, ())


# ---------------------------------------------------------------- demo on a hypothetical case
def _naive_forecast(history: list[dict], t: datetime, renewal: datetime) -> Forecast:
    """Placeholder until the model exists: repeat the last 7 days of SERVED usage."""
    recent = history[-28:]
    out, i = [], 0
    while t < renewal and recent:
        r = recent[i % len(recent)]
        out.append((t, r["general_served_mb"], r["social_served_mb"]))
        t += timedelta(hours=6)
        i += 1
    return out


def _gb(mb: int) -> str:
    return f"{mb / 1024:.2f} GB"


def main() -> None:
    from takfi import catalog as catalog_module
    from takfi.generator.cases import OPERATORS, START, build

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="case id, e.g. mob_75-B")
    parser.add_argument("--day", type=int, required=True, help="decision at the start of this cycle day (1-based)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    found = [(op, s, r) for op in OPERATORS for s, r in build(op) if s["case_id"] == args.case]
    if not found:
        sys.exit(f"unknown case: {args.case}")
    op, summary, records = found[0]
    cat = catalog_module.load(op)
    plan = cat.plans[summary["plan_id"]]
    wallet = Wallet()
    renewal = wallet.start_cycle(plan, START)
    t = START + timedelta(days=args.day - 1)
    history = [r for r in records if datetime.fromisoformat(r["period_start"]) < t]
    for r in history:  # real balances up to t
        wallet.consume(datetime.fromisoformat(r["period_start"]), r["general_demand_mb"], r["social_demand_mb"])

    rec = recommend(wallet, cat, t, renewal, _naive_forecast(history, t, renewal))
    b = rec.budget
    print(f"{summary['case_id']} | {plan.name} ({OPERATORS[op]}) | اليوم {args.day} | باقي {b.days_left} يوم على التجديد")
    print(f"الرصيد: عام {_gb(wallet.balance_mb(GENERAL, t))} | سوشيال "
          f"{'غير محدود' if b.social_mb_per_day is None else _gb(wallet.balance_mb(SOCIAL, t))}")
    print(f"الحد اليومي بدون شراء: عام {b.general_mb_per_day} MB/يوم | سوشيال "
          f"{'غير محدود' if b.social_mb_per_day is None else str(b.social_mb_per_day) + ' MB/يوم'} ({b.note})")
    print(f"لو استمر على استهلاكه: عجز {_gb(rec.no_purchase.deficit_mb)} "
          f"(عام {_gb(rec.no_purchase.general_deficit_mb)}، سوشيال {_gb(rec.no_purchase.social_deficit_mb)})")
    describe = lambda o: (" + ".join(cat.addons[a].name for a in o.addon_ids)
                          + f" = {o.cost_halala / 100:g} ريال، يبقى منها غير مستخدم {_gb(o.unused_addon_mb)}")
    if rec.best is None and rec.best_partial is None:
        print("التوصية: لا يحتاج شراء.")
    elif rec.best:
        print("أرخص إضافة تكفي:", describe(rec.best))
        for o in rec.alternatives:
            print("  بديل:", describe(o))
    else:
        print("ما فيه إضافة تغطي كامل العجز. الأقرب:", describe(rec.best_partial),
              f"| يبقى عجز {_gb(rec.best_partial.deficit_mb)}")


if __name__ == "__main__":
    main()
