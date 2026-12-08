"""Audit of the target label and of the censoring, before training.

    uv run python -m takfi.evaluation.label_audit --name n10000     # -> label_audit.md

1. Exhaustion vs deficit, BOTH directions: cycles with one and not the other, and the time gap.
   The observed balance is the sum of every active grant (carry-over, plan, add-ons), which the
   integrity check balances_match_grants verifies; so "balance = 0" means nothing eligible is left.
2. Selection bias of censoring: the regression target "usage from t to renewal" is only trustworthy
   when the allowance does not run out before renewal. Dropping the other windows keeps a lighter,
   calmer sample. We measure how different the kept windows are from all windows, on TRUE demand.
Uses truth tables: this is an audit, never an input to a model.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from takfi.evaluation.labels import exhaustion_events
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, split_groups


def agreement(t: dict, social_counts: bool = False) -> dict:
    c = t["truth_cycles"].merge(exhaustion_events(t["usage_records"], social_counts, t["allowance_grants"]),
                                on=["customer_id", "cycle_index"], how="left")
    d, e = c.first_deficit_at.notna(), c.first_exhaustion_at.notna()
    gap = (c.first_exhaustion_at - c.first_deficit_at)[d & e].dt.total_seconds() / 3600
    return {"cycles": len(c), "both": int((d & e).sum()), "neither": int((~d & ~e).sum()),
            "deficit_without_exhaustion": int((d & ~e).sum()), "exhaustion_without_deficit": int((~d & e).sum()),
            "same_period": float((gap == 0).mean()), "gap_min_h": float(gap.min()), "gap_max_h": float(gap.max()),
            "label_later_share": float((gap > 0).mean()), "label_earlier_share": float((gap < 0).mean())}


def censoring_bias(t: dict, groups: pd.Series | None = None, cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per snapshot time (each period start inside a cycle, fit-period data only): true demand left
    until renewal, and whether the window is censored (exhaustion before renewal, after t)."""
    p = t["truth_periods"][["customer_id", "cycle_index", "period_start", "general_demand_mb", "social_demand_mb",
                            "general_served_mb", "social_served_mb"]].copy()
    p["demand"] = p.general_demand_mb + p.social_demand_mb
    p["served"] = p.general_served_mb + p.social_served_mb
    p = p.sort_values(["customer_id", "period_start"])
    grp = p.groupby(["customer_id", "cycle_index"])
    # demand / served from this period to renewal (reverse cumulative sum)
    p["demand_left"] = grp.demand.transform(lambda x: x[::-1].cumsum()[::-1])
    p["served_left"] = grp.served.transform(lambda x: x[::-1].cumsum()[::-1])
    ex = exhaustion_events(t["usage_records"])
    p = p.merge(ex, on=["customer_id", "cycle_index"], how="left")
    p["censored"] = p.first_exhaustion_at.notna() & (p.first_exhaustion_at >= p.period_start)
    p = p[~(p.first_exhaustion_at < p.period_start).fillna(False)]  # after exhaustion: no forecast needed
    if groups is None:  # in-memory run with every customer (tests): the split can be computed
        from takfi.evaluation.splits import assign_groups, cutoff
        groups = assign_groups(t["subscriptions"])
        cut = cutoff(t["billing_cycles"], groups)
    renew = t["billing_cycles"].set_index(["customer_id", "cycle_index"]).renewal_date
    p["renewal"] = renew.reindex(pd.MultiIndex.from_frame(p[["customer_id", "cycle_index"]])).to_numpy()
    fit = p.customer_id.map(groups).ne("test") & (p.renewal <= cut)
    return p[fit].merge(t["truth_profiles"][["customer_id", "scenario"]], on="customer_id")


def to_markdown(name: str, a: dict, p: pd.DataFrame) -> str:
    kept, cens = p[~p.censored], p[p.censored]
    q = lambda s, x: f"{s.quantile(x):,.0f}"
    lines = [f"# تدقيق الهدف والرقابة ({name})", "",
             "## 1. النفاد المرصود مقابل العجز الحقيقي (الاتجاهين)", "",
             f"- دورات: {a['cycles']:,}. الاثنين: {a['both']:,}. ولا واحد: {a['neither']:,}.",
             f"- عجز بدون نفاد مرصود: **{a['deficit_without_exhaustion']}**. نفاد بدون عجز: **{a['exhaustion_without_deficit']}** "
             "(الطلب ساوى الرصيد بالضبط، أو اشترى إضافة في نفس الفترة).",
             f"- نفس الفترة: {a['same_period']:.1%}. الهدف أبكر من العجز: {a['label_earlier_share']:.1%}، أبطأ: {a['label_later_share']:.1%}. "
             f"الفرق من {a['gap_min_h']:+.0f} إلى {a['gap_max_h']:+.0f} ساعة.",
             "- الرصيد المرصود = مجموع كل الحصص الفعالة (المرحَّل والباقة والإضافات)، ويتحقق منه فحص `balances_match_grants`.", "",
             "## 2. انحياز الاختيار من استبعاد النوافذ المراقَبة", "",
             f"بيانات التدريب فقط (قبل تاريخ الفصل، بدون عملاء Test): {len(p):,} لحظة. "
             f"المراقَبة (ينفد قبل التجديد): **{p.censored.mean():.1%}**.", "",
             "| | كل اللحظات | المحتفظ بها | المستبعدة |", "|---|---|---|---|",
             f"| الطلب الحقيقي حتى التجديد، الوسيط (MB) | {q(p.demand_left, .5)} | {q(kept.demand_left, .5)} | {q(cens.demand_left, .5)} |",
             f"| P90 | {q(p.demand_left, .9)} | {q(kept.demand_left, .9)} | {q(cens.demand_left, .9)} |",
             f"| المرصود ÷ الطلب الحقيقي (مجموع) | {p.served_left.sum() / p.demand_left.sum():.1%} | "
             f"{kept.served_left.sum() / kept.demand_left.sum():.1%} | {cens.served_left.sum() / cens.demand_left.sum():.1%} |", "",
             "| السيناريو | نسبة اللحظات المستبعدة |", "|---|---|"]
    for s, v in p.groupby("scenario").censored.mean().sort_values(ascending=False).items():
        lines.append(f"| {s} | {v:.0%} |")
    lines += ["", "**القراءة:** النوافذ المحتفظ بها أخف وأهدأ من الكل، فنموذج انحدار مدرَّب عليها وحدها يميل لتقليل التوقع "
              "عند العملاء الثقيلين وعند التغيّر، وهم بالضبط اللي يهمنا. لذلك: (1) قرار «هل ينفد» يأخذه المصنّف المدرَّب "
              "على كل النوافذ بالهدف المرصود، لا الانحدار؛ (2) نقيس خطأ الانحدار على النوافذ المستبعدة بالطلب الحقيقي "
              "(محاكاة فقط) ونعلنه."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = load_dev_run(args.name)  # development customers only
    groups, cut = split_groups(args.name)
    manifest = json.loads((OUTPUT_DIR / args.name / "manifest.json").read_text(encoding="utf-8"))
    social = not (manifest.get("rule_overrides") or {}).get("social_fallback_to_general", True)
    text = to_markdown(args.name, agreement(t, social), censoring_bias(t, groups, cut))
    (OUTPUT_DIR / args.name / "label_audit.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
