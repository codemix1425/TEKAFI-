"""Everything the API answers, computed from what is known at time `at` for one customer.

Customers: the TEST customers (never used to train or choose anything), in their 3rd cycle.
Sources (no number is made up here):
- features: p1/model_table_test.parquet (the snapshot features, built from observed data only)
- risk: version E (p1/E, see models/p11.py), P(general allowance runs out before renewal),
  calibrated; alert at E's validation threshold (false alerts <= 10%)
- future demand, run-out date, shortage, recommendation, what-if: Monte Carlo (strategy chosen on
  validation, model/forecast_selection.json) through the real allowance engine
- reasons: TreeSHAP of D's classifier, in Arabic (models.explain)
- model performance: p1/final_d.json (the one-time frozen test run of D) and p1/E/test_posthoc.json
Label columns of the table (event_at, already_event, ...) are NEVER returned to a customer view.
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations_with_replacement

import lightgbm as lgb
import numpy as np
import pandas as pd

from takfi.catalog import UNLIMITED_MB
from takfi.decision import montecarlo as mc
from takfi.decision import plan_fit
from takfi.decision.optimizer import daily_budget
from takfi.engine import GENERAL, SOCIAL
from takfi.generator.run import OUTPUT_DIR
from takfi.models.p11 import FEATURES_E
from takfi.models.dataset import run_catalogs, split_groups
from takfi.models.explain import ARABIC

N_SIMS = 300          # forecast paths; the recommendation and what-if run the same paths
SCREEN_SIMS = 40      # first pass on a subset; the full run only near the safety level
SCREEN_MARGIN = 0.2
CUT_SIMS = 40         # paths used for the "or reduce usage by" figure
SAFETY = 0.8          # advertised chance that the recommendation lasts until renewal (forecast_eval POLICY_SAFETY)
DATE_MIN_P = 0.5      # a run-out date is shown only when at least half of the paths run out
H = pd.Timedelta(hours=6)
SLOTS = ["00–06", "06–12", "12–18", "18–24"]
DAYS_AR = ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
LABELS = {"first_deficit_at", "first_exhaustion_at", "event_known_at", "event_at", "already_event", "event_ahead",
          "hours_to_event", "known_event_at_t", "eligible_at_t", "target_at_t", "general_next_mb", "social_next_mb",
          "general_next_ok", "social_next_ok", "general_true_next_mb", "social_true_next_mb", "scenario", "cv",
          "noise_family", "label_mature", "role", "p1_role"}


def _iso(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).isoformat()


def _mb(x) -> float | None:
    if x is None or pd.isna(x):
        return None
    return None if x >= UNLIMITED_MB // 2 else round(float(x), 1)


class Store:
    def __init__(self, name: str = "n10000"):
        self.name = name
        root, p1 = OUTPUT_DIR / name, OUTPUT_DIR / name / "p1"
        groups, _ = split_groups(name)
        self.ids = sorted(groups.index[groups == "test"])
        flt = [("customer_id", "in", self.ids)]
        obs = {k: pd.read_parquet(root / "observed" / f"{k}.parquet", filters=flt)
               for k in ("customers", "subscriptions", "billing_cycles", "usage_records", "allowance_grants",
                         "allowance_debits", "addon_purchases")}
        self.cats = run_catalogs(name)
        subs = obs["subscriptions"].merge(obs["customers"], on="customer_id")
        self.plan = {r.customer_id: self.cats[r.operator].plans[r.plan_id] for r in subs.itertuples()}
        self.operator = dict(zip(subs.customer_id, subs.operator))
        self.tenure = dict(zip(subs.customer_id, subs.tenure_days_at_start))
        self.cycles = obs["billing_cycles"]
        by = lambda k: dict(tuple(obs[k].groupby("customer_id")))
        self.rec, self.grants, self.debits = by("usage_records"), by("allowance_grants"), by("allowance_debits")
        self.buys = by("addon_purchases")

        # product alert model: E (P1.1). D failed the one-time test run (label-maturity bias): see p11.py
        self.version = "E"
        table = pd.read_parquet(p1 / "model_table_test.parquet")
        preds = pd.read_parquet(p1 / "E" / "predictions_test.parquet")
        table = table.merge(preds.drop(columns="cycle_index", errors="ignore"), on=["customer_id", "t"], how="left", validate="one_to_one")
        self.snaps = table.drop(columns=[c for c in LABELS if c in table.columns])
        self.snaps = self.snaps.set_index(["customer_id", "t"]).sort_index()
        self.clf = lgb.Booster(model_file=str(p1 / "E" / "classifier.txt"))
        check = json.loads((p1 / "E" / "check.json").read_text())
        self.alert_threshold = float(check["thresholds"]["model|false_alert_rate|0.1"])  # chosen on validation
        self.final_d = json.loads((p1 / "final_d.json").read_text())
        self.test_e = json.loads((p1 / "E" / "test_posthoc.json").read_text())
        self.strategy = json.loads((root / "model" / "forecast_selection.json").read_text())["chosen"]
        self.clock = self._demo_clock()

    # ------------------------------------------------------------ time
    def _demo_clock(self) -> pd.Timestamp:
        """One shared 'now' for the demo: the time on the 6-hour grid at which the most test
        customers are inside their 3rd cycle with at least 7 days of it behind them."""
        c3 = self.cycles[self.cycles.cycle_index == 3]
        start, end = c3.cycle_start + pd.Timedelta(days=7), c3.renewal_date - H
        grid = pd.date_range(start.min().floor("6h"), end.max(), freq="6h")
        counts = [((start <= g) & (g <= end)).sum() for g in grid]
        return grid[int(np.argmax(counts))]

    def at_for(self, cid: str, at: str | None) -> pd.Timestamp:
        """The snapshot of this customer at `at` (default: the demo clock), clipped to its 3rd cycle."""
        if cid not in self.plan:
            raise KeyError(cid)
        ts = self.snaps.loc[cid].index
        t = self.clock if at is None else pd.Timestamp(at)
        t = t.tz_localize(None) if t.tzinfo else t
        i = ts.searchsorted(t, side="right") - 1
        return ts[max(min(i, len(ts) - 1), 0)]

    def _cycle(self, cid: str, t: pd.Timestamp) -> pd.Series:
        c = self.cycles[(self.cycles.customer_id == cid) & (self.cycles.cycle_start <= t)]
        return c.sort_values("cycle_start").iloc[-1]

    def timeline(self, cid: str) -> dict:
        ts = self.snaps.loc[cid].index
        return {"first": _iso(ts.min()), "last": _iso(ts.max()), "step_hours": 6, "default": _iso(self.at_for(cid, None))}

    # ------------------------------------------------------------ views
    def customers(self, at: str | None = None, limit: int = 50, min_risk: float = 0.0) -> list[dict]:
        out = []
        for cid in self.ids:
            t = self.at_for(cid, at)
            row = self.snaps.loc[(cid, t)]
            if row.p_cal >= min_risk:
                out.append({"customer_id": cid, "operator": self.operator[cid], "plan": self.plan[cid].name,
                            "risk": round(float(row.p_cal), 3), "alert": bool(row.p_cal >= self.alert_threshold),
                            "general_left_share": None if pd.isna(row.general_left_share) else round(float(row.general_left_share), 3),
                            "days_left": round(float(row.hours_left) / 24, 1)})
        return sorted(out, key=lambda r: -r["risk"])[:limit]

    def status(self, cid: str, at: str | None = None) -> dict:
        t = self.at_for(cid, at)
        row, plan, cyc = self.snaps.loc[(cid, t)], self.plan[cid], self._cycle(cid, t)
        q = {k: {p: round(float(row[f"{k}_{p}"]), 1) for p in ("p10", "p50", "p90")} for k in ("general", "social")}
        return {
            "customer_id": cid, "at": _iso(t), "timeline": self.timeline(cid),
            "operator": self.operator[cid], "plan": {"id": plan.plan_id, "name": plan.name, "general_gb": plan.general_gb,
                                                     "social_gb": plan.social_gb, "price_sar": plan.price_halala / 100,
                                                     "cycle_days": plan.cycle_days,
                                                     "social_fallback_to_general": plan.social_fallback_to_general},
            "cycle": {"index": int(cyc.cycle_index), "start": _iso(cyc.cycle_start), "renewal": _iso(cyc.renewal_date),
                      "days_left": round(float(row.hours_left) / 24, 2)},
            "balance": {"general_mb": _mb(row.general_balance_est_mb), "general_granted_mb": _mb(row.general_granted_mb),
                        "social_mb": None if bool(row.social_unlimited) else _mb(row.social_balance_est_mb),
                        "social_granted_mb": None if bool(row.social_unlimited) else _mb(row.social_granted_mb),
                        "social_unlimited": bool(row.social_unlimited),
                        "hours_since_latest_record": None if pd.isna(row.hours_since_latest_record) else float(row.hours_since_latest_record)},
            "risk": {"probability": round(float(row.p_cal), 3), "alert": bool(row.p_cal >= self.alert_threshold),
                     "alert_threshold": self.alert_threshold,
                     "level": "high" if row.p_cal >= self.alert_threshold else "medium" if row.p_cal >= 0.5 else "low"},
            "next_6h_mb": q,
            "usage": {"general_avg_3d_mb_per_day": round(float(row.general_avg_3d_mb or 0) * 4, 1),
                      "general_avg_14d_mb_per_day": round(float(row.general_avg_14d_mb or 0) * 4, 1),
                      "ratio_3d_vs_prev11d": None if pd.isna(row.ratio_3d_prev11d) else round(float(row.ratio_3d_prev11d), 2)},
        }

    def history(self, cid: str, at: str | None = None) -> dict:
        """Daily observed usage and the last seen balance per day, from records that had arrived by t."""
        t = self.at_for(cid, at)
        r = self.rec[cid]
        r = r[(r.period_start < t) & (r.record_available_at <= t).fillna(False)].copy()
        r["day"] = r.period_start.dt.floor("D")
        d = r.groupby("day").agg(general_mb=("general_used_mb", "sum"), social_mb=("social_used_mb", "sum"),
                                 periods=("period_start", "size"), general_balance_mb=("general_balance_mb", "last"))
        b = self.buys.get(cid)
        buys = [] if b is None else [{"at": _iso(x.purchased_at), "addon_id": x.addon_id,
                                      "name": self.cats[self.operator[cid]].addons[x.addon_id].name,
                                      "price_sar": x.price_halala / 100}
                                     for x in b[b.purchased_at < t].itertuples()]
        cyc = self.cycles[(self.cycles.customer_id == cid) & (self.cycles.cycle_start < t)]
        return {"customer_id": cid, "at": _iso(t),
                "days": [{"day": _iso(i), "general_mb": float(x.general_mb), "social_mb": float(x.social_mb),
                          "complete": int(x.periods) == 4,
                          "general_balance_mb": None if pd.isna(x.general_balance_mb) else float(x.general_balance_mb)}
                         for i, x in d.iterrows()],
                "renewals": [_iso(x) for x in cyc.cycle_start], "purchases": buys}

    # ------------------------------------------------------------ Monte Carlo
    def _ctx(self, cid: str, t: pd.Timestamp) -> tuple[mc.Context, pd.Timestamp]:
        cyc = self._cycle(cid, t)
        ctx = mc.prepare(self.plan[cid], self.rec[cid], self.grants[cid], self.debits.get(cid, self.debits[next(iter(self.debits))].iloc[:0]),
                         cyc.cycle_start, cyc.renewal_date, t)
        return ctx, cyc.renewal_date

    @lru_cache(maxsize=4096)
    def _paths(self, cid: str, t: pd.Timestamp, n: int, seed: int = 0):
        ctx, renewal = self._ctx(cid, t)
        d = mc.draw(ctx, self.strategy, n, np.random.default_rng(seed), t)
        return ctx, renewal, d

    def forecast(self, cid: str, at: str | None = None) -> dict:
        t = self.at_for(cid, at)
        ctx, renewal, d = self._paths(cid, t, N_SIMS)
        out = {"customer_id": cid, "at": _iso(t), "renewal": _iso(renewal), "method": f"monte_carlo/{self.strategy}",
               "paths": N_SIMS}
        if d is None:
            return out | {"available": False, "reason": "سجل الاستهلاك أقل من 3 أيام كاملة: نعرض احتمال النموذج فقط"}
        paths, source, regime, n_days = d
        ex, de = mc.run_paths(ctx.wallet, ctx.times, paths, t)
        p_run_out = float(np.isfinite(ex).mean())
        date = None
        if p_run_out >= DATE_MIN_P:
            qs = {k: float(np.quantile(ex, q, method="inverted_cdf")) for k, q in (("early", 0.1), ("likely", 0.5), ("late", 0.9))}
            date = {k: (_iso(t + pd.Timedelta(hours=v)) if np.isfinite(v) else None) for k, v in qs.items()}
        dem = paths[:, len(ctx.pending):]
        daily = dem.sum(axis=2)
        n_days_left = max(int(np.ceil(daily.shape[1] / 4)), 1)
        per_day = np.add.reduceat(daily, np.arange(0, daily.shape[1], 4), axis=1) if daily.shape[1] else np.zeros((len(daily), 1))
        fan = [{"day": i + 1, "p10": float(np.quantile(per_day[:, i], 0.1)), "p50": float(np.quantile(per_day[:, i], 0.5)),
                "p90": float(np.quantile(per_day[:, i], 0.9))} for i in range(per_day.shape[1])]
        return out | {
            "available": True, "history_source": source, "regime": regime, "history_days_used": n_days,
            "p_run_out": round(p_run_out, 3), "run_out_date": date, "date_shown_rule": f"تاريخ النفاد يظهر فقط لما احتمال النفاد ≥ {DATE_MIN_P:.0%}",
            "shortage_mb": {k: float(np.quantile(de, q)) for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
            "demand_until_renewal_mb": {k: float(np.quantile(dem.sum(axis=(1, 2)), q)) for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
            "daily_fan_mb": fan[:n_days_left],
        }

    def explain(self, cid: str, at: str | None = None, k: int = 4) -> dict:
        t = self.at_for(cid, at)
        x = self.snaps.loc[[(cid, t)], FEATURES_E]
        contrib = self.clf.predict(x, pred_contrib=True)[0]
        s = pd.Series(contrib[:-1], index=FEATURES_E).sort_values()
        item = lambda f, v: {"feature": f, "text": ARABIC[f], "value": None if pd.isna(x[f].iloc[0]) else float(x[f].iloc[0]),
                             "push": round(float(v), 3)}
        return {"customer_id": cid, "at": _iso(t), "risk": round(float(self.snaps.loc[(cid, t)].p_cal), 3),
                "raises_risk": [item(f, v) for f, v in s[::-1].head(k).items() if v > 0],
                "lowers_risk": [item(f, v) for f, v in s.head(k).items() if v < 0],
                "note": "أثر كل عامل على احتمال النفاد (SHAP على مقياس log-odds)"}

    def _actions(self, cid: str) -> list[tuple]:
        cat = self.cats[self.operator[cid]]
        addons = sorted(cat.addons.values(), key=lambda a: a.addon_id)
        acts = [()] + [c for k in (1, 2) for c in combinations_with_replacement(addons, k)]
        return sorted(acts, key=lambda a: (sum(x.price_halala for x in a), len(a), tuple(x.addon_id for x in a)))

    def _describe(self, a: tuple, p: float, de: np.ndarray) -> dict:
        return {"addons": [{"id": x.addon_id, "name": x.name, "general_gb": x.general_gb, "social_gb": x.social_gb,
                            "validity_days": x.validity_days, "price_sar": x.price_halala / 100} for x in a],
                "cost_sar": sum(x.price_halala for x in a) / 100, "p_lasts": round(p, 3),
                "expected_shortage_mb": round(float(de.mean()), 1)}

    def recommendations(self, cid: str, at: str | None = None, safety: float = SAFETY) -> dict:
        return self._recommend(cid, self.at_for(cid, at), float(safety))

    @lru_cache(maxsize=1024)
    def _recommend(self, cid: str, t: pd.Timestamp, safety: float) -> dict:
        # the same paths as the forecast card, so "if you buy nothing" equals the run-out chance shown beside it
        ctx, renewal, d = self._paths(cid, t, N_SIMS)
        b = daily_budget(ctx.wallet, t.to_pydatetime(), renewal.to_pydatetime())
        budget = {"days_left": b.days_left, "general_mb_per_day": b.general_mb_per_day,
                  "social_mb_per_day": b.social_mb_per_day, "note": b.note}
        out = {"customer_id": cid, "at": _iso(t), "safety": safety, "daily_budget_without_buying": budget}
        if d is None:
            return out | {"available": False, "reason": "سجل الاستهلاك قصير: لا نوصي بشراء بدون بيانات كافية"}
        paths = d[0]
        tried, chosen = [], None
        screen = paths[:SCREEN_SIMS]
        _, de_none = mc.run_paths(ctx.wallet, ctx.times, paths, t, ())
        cap = lambda a: sum(UNLIMITED_MB if x.general_gb is None else x.general_mb + (0 if x.social_gb is None else x.social_mb)
                            for x in a)
        for a in self._actions(cid):
            # exact pruning: buying X MB lowers a path's shortage by at most X, so an action whose
            # capacity is below the shortage in more than (1 - safety) of the paths cannot reach it
            if a and float((de_none <= cap(a)).mean()) < safety:
                continue
            # screening on a subset of the paths: an action far from the level is not run on all of them
            _, de = mc.run_paths(ctx.wallet, ctx.times, screen, t, a)
            p = float((de == 0).mean())
            if a == ():
                de = de_none
                p = float((de == 0).mean())
            elif p >= safety - SCREEN_MARGIN:
                _, de = mc.run_paths(ctx.wallet, ctx.times, paths, t, a)
                p = float((de == 0).mean())
            tried.append((a, p, de))
            if p >= safety:
                chosen = (a, p, de)
                break
        if chosen is None:  # nothing reaches the level: the largest add-ons (pruned above) are candidates too
            done = {x[0] for x in tried}
            for a in sorted(self._actions(cid), key=lambda a: -cap(a))[:4]:
                if a not in done:
                    _, de = mc.run_paths(ctx.wallet, ctx.times, paths, t, a)
                    tried.append((a, float((de == 0).mean()), de))
        if chosen is None:  # smallest expected shortage, then best chance, then price
            chosen = min(tried, key=lambda x: (x[2].mean(), -x[1], sum(y.price_halala for y in x[0])))
        none = tried[0]
        alts = []
        if chosen[0]:
            seen = {x[0] for x in tried}
            budget_sar = sum(x.price_halala for x in chosen[0]) * 2
            for a in self._actions(cid):
                if len(alts) >= 2 or sum(x.price_halala for x in a) > budget_sar:
                    break
                if a in seen or float((de_none <= cap(a)).mean()) < safety:
                    continue
                _, de = mc.run_paths(ctx.wallet, ctx.times, screen, t, a)
                if float((de == 0).mean()) < safety:
                    continue
                _, de = mc.run_paths(ctx.wallet, ctx.times, paths, t, a)
                p = float((de == 0).mean())
                if p >= safety:
                    alts.append(self._describe(a, p, de))
        need = np.array([self._min_reduction(ctx, paths[k:k + 1], t) for k in range(min(len(paths), CUT_SIMS))])
        cut = float(np.quantile(need, safety, method="inverted_cdf"))
        action = "no_purchase" if not chosen[0] else "buy"
        return out | {"available": True, "action": action, "reached_safety": chosen[1] >= safety,
                      "no_purchase": self._describe((), none[1], none[2]),
                      "recommended": self._describe(*chosen), "alternatives": alts,
                      "or_reduce_usage_by": round(cut, 2),
                      "text": self._text(action, chosen, cut, safety)}

    @staticmethod
    def _min_reduction(ctx, path, t, iters: int = 5) -> float:
        f = lambda r: mc.run_paths(ctx.wallet, ctx.times, path, t, (), r)[1][0]
        if f(0.0) == 0:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid) == 0 else (mid, hi)
        return hi

    @staticmethod
    def _text(action, chosen, cut, safety) -> str:
        if action == "no_purchase":
            return f"باقتك تكفي حتى التجديد بنسبة {chosen[1]:.0%} تقريبًا. لا تحتاج تشتري شيء."
        names = " + ".join(x.name for x in chosen[0])
        cost = sum(x.price_halala for x in chosen[0]) / 100
        s = f"أرخص حل يكفيك حتى التجديد: {names} بـ{cost:g} ريال (يكفي في {chosen[1]:.0%} من السيناريوهات)."
        if cut > 0 and cut < 1:
            s += f" أو خفّف استهلاكك بنحو {cut:.0%}."
        return s

    def whatif(self, cid: str, at: str | None = None, addons: tuple[str, ...] = (), reduce: float = 0.0,
               increase: float = 0.0) -> dict:
        """Re-run the same paths through the engine with a purchase now and/or a change of future usage."""
        t = self.at_for(cid, at)
        ctx, renewal, d = self._paths(cid, t, N_SIMS)  # same paths as the forecast card
        if d is None:
            return {"available": False}
        cat = self.cats[self.operator[cid]]
        a = tuple(cat.addons[x] for x in addons)
        paths = d[0]
        factor = (1 - reduce) * (1 + increase)
        ex, de = mc.run_paths(ctx.wallet, ctx.times, paths, t, a, 1 - factor)
        p = float(np.isfinite(ex).mean())
        date = None
        # with a purchase the plan's balance can still hit zero while the add-on covers the rest:
        # a run-out date is only given when most paths still fall short
        if p >= DATE_MIN_P and float((de > 0).mean()) >= DATE_MIN_P:
            date = _iso(t + pd.Timedelta(hours=float(np.quantile(ex, 0.5, method="inverted_cdf"))))
        return {"customer_id": cid, "at": _iso(t), "addons": list(addons), "usage_change": round(factor - 1, 3),
                "p_run_out": round(p, 3), "p_lasts": round(float((de == 0).mean()), 3),
                "likely_run_out": date, "expected_shortage_mb": round(float(de.mean()), 1),
                "cost_sar": sum(x.price_halala for x in a) / 100}

    def dna(self, cid: str, at: str | None = None) -> dict:
        """Usage DNA from the last 28 days of arrived records: level, regularity, peak time, week shape, mix."""
        t = self.at_for(cid, at)
        r = self.rec[cid]
        r = r[(r.period_start >= t - pd.Timedelta(days=28)) & (r.period_start < t) & (r.record_available_at <= t).fillna(False)]
        r = r.dropna(subset=["general_used_mb", "social_used_mb"])
        if len(r) < 8:
            return {"customer_id": cid, "available": False}
        tot = r.general_used_mb + r.social_used_mb
        day = tot.groupby(r.period_start.dt.floor("D")).sum()
        slot = tot.groupby(r.period_start.dt.hour // 6).mean()
        dow = day.groupby(day.index.dayofweek).mean()
        cv = float(day.std() / day.mean()) if day.mean() > 0 else 0.0
        return {"customer_id": cid, "at": _iso(t), "available": True, "days": int(len(day)),
                "level_mb_per_day": round(float(day.median()), 1),
                "regularity": "منتظم" if cv < 0.3 else "متوسط التذبذب" if cv < 0.6 else "متذبذب", "daily_cv": round(cv, 2),
                "peak_slot": SLOTS[int(slot.idxmax())], "slot_share": {SLOTS[int(i)]: round(float(v / slot.sum()), 3) for i, v in slot.items()},
                "peak_day": DAYS_AR[int(dow.idxmax())], "weekday_mb": {DAYS_AR[int(i)]: round(float(v), 1) for i, v in dow.items()},
                "social_share": round(float(r.social_used_mb.sum() / max(tot.sum(), 1)), 3)}

    # ------------------------------------------------------------ plan fit
    @lru_cache(maxsize=2048)
    def _plans(self, cid: str, t: pd.Timestamp) -> dict:
        plan = self.plan[cid]
        cyc = self.cycles[(self.cycles.customer_id == cid) & (self.cycles.renewal_date <= t)]
        b = self.buys.get(cid)
        spend = []
        for c in cyc.itertuples():  # completed cycles: plan price + add-ons bought in them
            extra = 0 if b is None else b[(b.purchased_at >= c.cycle_start) & (b.purchased_at < c.renewal_date)].price_halala.sum()
            spend.append((plan.price_halala + extra) / 100)
        return {"customer_id": cid, "at": _iso(t)} | plan_fit.advise(plan, self.cats[self.operator[cid]], self.rec[cid], t, spend)

    def plans(self, cid: str, at: str | None = None) -> dict:
        return self._plans(cid, self.at_for(cid, at))

    # ------------------------------------------------------------ alerts the customer configures
    def alert_presets(self) -> dict:
        """Sensitivity levels = thresholds chosen on validation, with E's (post-hoc) test results."""
        rows = {(r["match"], r["target"]): r for r in self.test_e["comparison"]["rows"] if r["method"] == "model"}
        th = json.loads((OUTPUT_DIR / self.name / "p1" / "E" / "check.json").read_text())["thresholds"]
        out = []
        for key, name, desc, k in (("early", "مبكر", "ينبّهك بدري، وبعض التنبيهات ممكن ما تصير", ("false_alert_rate", 0.2)),
                                   ("balanced", "متوازن (موصى به)", "توازن بين التبكير والدقة", ("false_alert_rate", 0.1)),
                                   ("quiet", "هادئ", "ينبّهك بس لما يكون النفاد شبه أكيد", ("recall_24h", 0.8))):
            r = rows[k]
            out.append({"key": key, "name": name, "description": desc, "threshold": th[f"model|{k[0]}|{k[1]}"],
                        "caught_24h_before": round(r["recall_24h"], 3), "false_alerts": round(r["false_alert_rate"], 3),
                        "median_lead_hours": r["median_lead_hours"]})
        return {"sensitivity": out, "days_before": [0, 1, 2, 3, 5], "balance_left": [0, 50, 30, 20, 10],
                "repeat": [{"key": "once", "name": "مرة وحدة"}, {"key": "12h", "name": "كل 12 ساعة"},
                           {"key": "daily", "name": "كل يوم"}],
                "note": "أرقام كل مستوى من عملاء Test (تقييم لاحق للنسخة E)."}

    @lru_cache(maxsize=2048)
    def risk_timeline(self, cid: str) -> dict:
        """Everything the customer's alert settings need, every 6 hours of the current cycle: model
        risk, share of general data left, and (once a day) the Monte Carlo likely run-out time.
        The alert rules run on the page, so the customer can change them and see the result."""
        s = self.snaps.loc[cid]
        out, last = [], None
        for t, row in s.iterrows():
            if last is None or (t - last) >= pd.Timedelta(days=1):
                ctx, renewal = self._ctx(cid, t)
                d = mc.draw(ctx, self.strategy, 100, np.random.default_rng(2), t)
                runout = None
                if d is not None:
                    ex, _ = mc.run_paths(ctx.wallet, ctx.times, d[0], t)
                    if np.isfinite(ex).mean() >= DATE_MIN_P:
                        runout = t + pd.Timedelta(hours=float(np.quantile(ex, 0.5, method="inverted_cdf")))
                last, last_runout = t, runout
            out.append({"t": _iso(t), "risk": round(float(row.p_cal), 3),
                        "general_left": None if pd.isna(row.general_left_share) else round(float(row.general_left_share), 3),
                        "hours_left": float(row.hours_left),
                        "likely_runout": _iso(last_runout) if last_runout is not None and last_runout > t else None})
        return {"customer_id": cid, "points": out}

    # ------------------------------------------------------------ operator
    def overview(self, at: str | None = None) -> dict:
        rows = []
        for cid in self.ids:
            t = self.at_for(cid, at)
            rows.append((cid, float(self.snaps.loc[(cid, t)].p_cal)))
        p = np.array([x[1] for x in rows])
        bins = [0, 0.1, 0.3, 0.5, 0.7, self.alert_threshold, 1.0001]
        hist = np.histogram(p, bins=bins)[0]
        return {"at": _iso(self.clock if at is None else pd.Timestamp(at)), "customers": len(rows),
                "alerts": int((p >= self.alert_threshold).sum()), "alert_threshold": self.alert_threshold,
                "risk_bins": [{"from": bins[i], "to": min(bins[i + 1], 1.0), "customers": int(hist[i])} for i in range(len(hist))],
                "operators": pd.Series([self.operator[c] for c, _ in rows]).value_counts().to_dict()}

    def performance(self) -> dict:
        """Test results as stored (no recomputation): the frozen one-time run of D (clean for D and the
        baselines) and the post-hoc score of E (the fix, scored after the test set had been opened)."""
        keep = ("method", "match", "target", "threshold", "false_alert_rate", "recall_24h", "precision", "f1_24h",
                "median_lead_hours", "ci_false_alert_rate", "ci_recall_24h", "event_cycles", "cycles", "alerts")
        pick = lambda f, m: [{k: r.get(k) for k in keep} for r in f["comparison"]["rows"] if r["method"] == m]
        rows = [dict(r, method="model", label="النموذج E (المنتج) · تقييم لاحق") for r in pick(self.test_e, "model")]
        rows += [dict(r, method="model_d", label="النموذج D (المجمّد) · فشل") for r in pick(self.final_d, "model")]
        rows += [dict(r, label="المتوسط المتحرك 3 أيام (مضبوط)") for r in pick(self.final_d, "moving_average_3d")]
        rows += [dict(r, label="قاعدة 80% (مضبوطة)") for r in pick(self.final_d, "alert_80")]
        return {"opened_at": self.final_d["opened_at"], "test": self.final_d["test"], "product_method": "model",
                "rows": rows, "e_minus_moving_average": self.test_e["comparison"]["model_minus_moving_average"],
                "calibration": {"E": self.test_e["calibration"], "D": self.final_d["calibration"]},
                "next_6h_quantiles": self.test_e["quantiles"],
                "note": ("Test فُتح مرة واحدة للنسخة المجمّدة D، وفشلت بسبب انحياز في قاعدة نضج الملصقات (دورات التدريب الثانية كلها نفاد). "
                         "أصلحنا القاعدة ودرّبنا E على بيانات التطوير فقط، وتحققنا منه على validation_late، ثم قيّمناه على Test: "
                         "نتيجة E لاحقة وليست اختبارًا نظيفًا. نتائج المتوسط المتحرك وقاعدة 80% نظيفة. بيانات اصطناعية.")}
