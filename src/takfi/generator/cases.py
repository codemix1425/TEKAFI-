"""Hypothetical user cases: three per plan, built and saved separately for each operator.

    uv run python -m takfi.generator.cases            # rebuild data/cases/<operator> and docs/cases/<operator>.md
    uv run python -m takfi.generator.cases --show mob_75-C

These are illustrative, hand-designed cases. Not real users, not the Phase 2 generator.
"""
import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from takfi import catalog
from takfi.catalog import MB_PER_GB, Plan
from takfi.engine import GENERAL, SOCIAL, Wallet

ROOT = Path(__file__).resolve().parents[3]
CASES_DIR = ROOT / "data" / "cases"
REPORT_DIR = ROOT / "docs" / "cases"
START = datetime(2026, 12, 6)  # Sunday
SEED = 42
PERIOD_SHARE = (0.08, 0.22, 0.32, 0.38)  # 00-06, 06-12, 12-18, 18-24
UNLIMITED_REF_GB_PER_DAY = {GENERAL: 4.0, SOCIAL: 3.0}  # sizing demand when there is no quota

# key: (Arabic label, pace = demand / quota before any change)
SCENARIOS = {
    "stable": ("استهلاك مستقر", 0.70),
    "heavy": ("استهلاك مرتفع ومستقر", 1.25),
    "jump": ("ارتفاع مفاجئ مستمر (روتين جديد)", 0.70),
    "spike": ("ارتفاع مؤقت (سفر)", 0.75),
    "gradual": ("ارتفاع تدريجي", 0.65),
    "shift": ("تحوّل نحو السوشيال", 0.80),
    "drop": ("انخفاض مفاجئ", 1.10),
    "weekend": ("ذروة نهاية الأسبوع", 0.80),
}
CHANGE_ROTATION = ("jump", "spike", "gradual", "shift", "drop", "weekend")
OPERATORS = {"stc": "stc", "mobily": "موبايلي", "zain": "زين"}
SEED_OFFSET = {"stc": 0, "mobily": 1000, "zain": 2000}


def reference_mb(plan: Plan) -> tuple[float, float]:
    """Cycle demand (general, social) that would exactly use the plan up."""
    def size(gb, kind):
        return (UNLIMITED_REF_GB_PER_DAY[kind] * plan.cycle_days if gb is None else gb) * MB_PER_GB

    general = size(plan.general_gb, GENERAL)
    if plan.social_gb == 0:  # social apps are paid from general data
        return general * 0.65, general * 0.35
    return general, size(plan.social_gb, SOCIAL)


def multipliers(scenario: str, day: int, days: int, date: datetime) -> tuple[float, float]:
    weekend = date.weekday() in (4, 5)  # Friday, Saturday
    g = s = 1.2 if weekend else 0.92
    change = int(days * 0.4)
    after = day >= change
    if scenario == "jump" and after:
        g, s = g * 2.2, s * 2.2
    elif scenario == "spike" and change <= day < change + max(1, days // 7):
        g, s = g * 3.0, s * 3.0
    elif scenario == "gradual" and after:
        ramp = 1 + 1.5 * (day - change + 1) / (days - change)
        g, s = g * ramp, s * ramp
    elif scenario == "shift" and after:
        g, s = g * 0.6, s * 2.4
    elif scenario == "drop" and after:
        g, s = g * 0.4, s * 0.4
    elif scenario == "weekend" and weekend:
        g, s = g * 1.8, s * 1.8
    return g, s


def demand(plan: Plan, scenario: str, rng: np.random.Generator):
    """Yield (timestamp, general_mb, social_mb) for one cycle, 4 periods a day."""
    days = plan.cycle_days
    pace = SCENARIOS[scenario][1]
    ref_g, ref_s = reference_mb(plan)
    for day in range(days):
        date = START + timedelta(days=day)
        mg, ms = multipliers(scenario, day, days, date)
        day_noise = rng.gamma(8, 1 / 8)
        for i, share in enumerate(PERIOD_SHARE):
            if days == 1 and scenario not in ("stable", "heavy"):
                mg, ms = multipliers(scenario, i, 4, date)  # one-day plans change within the day
            noise = day_noise * rng.gamma(12, 1 / 12) * share * pace / days
            yield date + timedelta(hours=6 * i), round(ref_g * mg * noise), round(ref_s * ms * noise)


def run_case(plan: Plan, scenario: str, seed: int) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    wallet = Wallet()
    renewal = wallet.start_cycle(plan, START)
    quotas = {GENERAL: plan.general_gb, SOCIAL: plan.social_gb}
    used_from = {GENERAL: 0, SOCIAL: 0}
    records, alert_80, totals = [], None, dict.fromkeys(("dg", "ds", "sg", "ss"), 0)
    for t, dg, ds in demand(plan, scenario, rng):
        r = wallet.consume(t, dg, ds)
        for debit in r.debits:
            kind = next(g.kind for g in wallet.grants if g.grant_id == debit.grant_id)
            used_from[kind] += debit.mb
        for key, mb in zip(totals, (dg, ds, r.general_served_mb, r.social_served_mb)):
            totals[key] += mb
        if alert_80 is None and any(gb and used_from[k] >= 0.8 * gb * MB_PER_GB for k, gb in quotas.items()):
            alert_80 = t
        records.append({
            "period_start": t.isoformat(sep=" "),
            "general_demand_mb": dg, "social_demand_mb": ds,
            "general_served_mb": r.general_served_mb, "social_served_mb": r.social_served_mb,
            "general_balance_mb": "" if plan.general_gb is None else r.general_balance_mb,
            "social_balance_mb": "" if plan.social_gb is None else r.social_balance_mb,
            "deficit_mb": r.deficit_mb,
        })

    deficit_at = wallet.first_deficit_at
    gb = lambda mb: round(mb / MB_PER_GB, 2)
    left = lambda kind, quota: "" if quota is None else gb(wallet.balance_mb(kind, renewal - timedelta(hours=6)))
    summary = {
        "operator": plan.operator, "plan_id": plan.plan_id, "plan_name": plan.name,
        "price_sar": plan.price_halala / 100, "cycle_days": plan.cycle_days,
        "general_quota_gb": "U" if plan.general_gb is None else plan.general_gb,
        "social_quota_gb": "U" if plan.social_gb is None else plan.social_gb,
        "scenario": scenario, "scenario_ar": SCENARIOS[scenario][0], "seed": seed,
        "demand_general_gb": gb(totals["dg"]), "demand_social_gb": gb(totals["ds"]),
        "served_general_gb": gb(totals["sg"]), "served_social_gb": gb(totals["ss"]),
        "deficit_gb": gb(totals["dg"] + totals["ds"] - totals["sg"] - totals["ss"]),
        "first_deficit_day": "" if deficit_at is None else (deficit_at - START).days + 1,
        "first_deficit_hour": "" if deficit_at is None else deficit_at.hour,
        "alert80_day": "" if alert_80 is None else (alert_80 - START).days + 1,
        "alert80_lead_hours": "" if deficit_at is None or alert_80 is None
        else int((deficit_at - alert_80).total_seconds() // 3600),
        "general_left_gb": left(GENERAL, plan.general_gb), "social_left_gb": left(SOCIAL, plan.social_gb),
    }
    return summary, records


def build(operator: str) -> list[tuple[dict, list[dict]]]:
    results = []
    for n, plan in enumerate(catalog.load(operator).plans.values()):
        for j, (letter, scenario) in enumerate(zip("ABC", ("stable", "heavy", CHANGE_ROTATION[n % 6]))):
            summary, records = run_case(plan, scenario, SEED + SEED_OFFSET[operator] + n * 10 + j)
            case_id = f"{plan.plan_id}-{letter}"
            results.append(({"case_id": case_id, **summary}, [{"case_id": case_id, **r} for r in records]))
    return results


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel reads Arabic
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _cell(s: dict) -> str:
    if s["first_deficit_day"] == "":
        left = [f"{v:g} {label}" for v, label in ((s["general_left_gb"], "عام"), (s["social_left_gb"], "سوشيال")) if v != ""]
        return "تكفي، يبقى " + " + ".join(left)
    return f"**عجز** يوم {s['first_deficit_day']} ({s['deficit_gb']:g} GB)"


def report(operator: str, results) -> str:
    summaries = [s for s, _ in results]
    cat = catalog.load(operator)
    lines = [
        f"# حالات افتراضية: {OPERATORS[operator]}",
        "",
        "ملف مولَّد: `uv run python -m takfi.generator.cases`. المستخدمون **افتراضيون**، واستهلاكهم من تصميمنا وليس من بيانات المشغّل.",
        "",
        "لكل باقة ثلاث حالات: **A** مستقر عند 70% من الباقة، و**B** مرتفع ومستقر عند 125%، و**C** تغيّر في السلوك يبدأ بعد 40% من الدورة.",
        "الأسعار شاملة الضريبة، و`U` سوشيال غير محدود. «عجز يوم 20» يعني أن أول طلب لم تغطّه الباقة كان في اليوم 20.",
        "",
        f"**تطبيقات السوشيال:** {', '.join(cat.rules.social_apps)}",
        "",
    ]
    for category, title in (("voice", "صوت وبيانات"), ("data", "بيانات فقط")):
        plans = [p for p in cat.plans.values() if p.category == category]
        lines += [f"## {title} ({len(plans)})", "",
                  "| الباقة | السعر | عام / سوشيال | أيام | A | B | C |", "|---|---|---|---|---|---|---|"]
        for p in plans:
            a, b, c = [s for s in summaries if s["plan_id"] == p.plan_id]
            lines.append(
                f"| {p.name} (`{p.plan_id}`) | {a['price_sar']:g} | {a['general_quota_gb']} / {a['social_quota_gb']} "
                f"| {p.cycle_days} | {_cell(a)} | {_cell(b)} | {c['scenario_ar']}: {_cell(c)} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", metavar="CASE_ID", help="print one case day by day")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    results = {op: build(op) for op in OPERATORS}
    if args.show:
        match = [r for rows in results.values() for r in rows if r[0]["case_id"] == args.show]
        if not match:
            sys.exit(f"unknown case id: {args.show} (example: mob_75-C)")
        print_case(*match[0])
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for op, rows in results.items():
        folder = CASES_DIR / op
        folder.mkdir(parents=True, exist_ok=True)
        _write_csv(folder / "user_cases.csv", [s for s, _ in rows])
        _write_csv(folder / "user_cases_periods.csv", [r for _, records in rows for r in records])
        (REPORT_DIR / f"{op}.md").write_text(report(op, rows), encoding="utf-8")
        print(f"{op}: {len(rows)} cases -> {folder} and {REPORT_DIR / (op + '.md')}")


def print_case(summary: dict, records: list[dict]) -> None:
    print(" | ".join(f"{k}={v}" for k, v in summary.items()))
    print("day  demand(g/s)      served(g/s)      balance(g/s) MB      deficit")
    for day in range(summary["cycle_days"]):
        rows = records[day * 4:day * 4 + 4]
        total = lambda key: sum(r[key] for r in rows)
        end = rows[-1]
        print(f"{day + 1:>3}  {total('general_demand_mb'):>6}/{total('social_demand_mb'):<8}"
              f"{total('general_served_mb'):>6}/{total('social_served_mb'):<8}"
              f"{end['general_balance_mb'] or 'U':>8}/{end['social_balance_mb'] if end['social_balance_mb'] != '' else 'U':<10}"
              f"{total('deficit_mb'):>8}")


if __name__ == "__main__":
    main()
