"""Score alerting methods on a generated run.

    uv run python -m takfi.evaluation.run                    # data/generated/default
    uv run python -m takfi.evaluation.run --name n10000

Features come from observed/ only. The target is "general allowance exhausted before renewal",
read from observed records (labels.py). Thresholds for matched comparisons are chosen on the
VALIDATION customers and reported on the TEST customers' last cycle (splits.py).
Results are synthetic: they show how methods compare on OUR simulated data, not real-world performance.
"""
import argparse
import json
import sys
import time
from functools import partial

import pandas as pd

from takfi.evaluation.labels import attach_labels
from takfi.evaluation.metrics import bootstrap, pick_threshold, pr_curve, score
from takfi.evaluation.splits import assign_groups, split
from takfi.features.snapshot import build_snapshots
from takfi.generator.run import OBSERVED, OUTPUT_DIR
from takfi.models.baselines import BASELINES, SCORES
from takfi.validation.report import load_run

TARGETS = {"recall_24h": 0.70, "false_alert_rate": 0.20}
MATCH_RECALL = (0.80, 0.90)
MATCH_FAR = (0.20,)


def evaluate(name: str) -> dict:
    t = load_run(name)
    snaps = build_snapshots({k: t[k] for k in OBSERVED})
    manifest = json.loads((OUTPUT_DIR / name / "manifest.json").read_text(encoding="utf-8"))
    fallback = (manifest.get("rule_overrides") or {}).get("social_fallback_to_general", True)
    snaps = attach_labels(snaps, t["truth_cycles"], t["usage_records"], social_counts=not fallback)
    snaps = snaps.merge(t["truth_profiles"][["customer_id", "scenario"]], on="customer_id")
    parts = split(snaps, assign_groups(t["subscriptions"]), t["billing_cycles"])
    val, test = parts["validation"], parts["test"]

    fixed, matched, curves = [], [], []
    for method, rule in BASELINES.items():
        fn = partial(rule, fallback=fallback)  # the baselines know the operator's public rules
        for group, s in (("all", snaps), ("test", test)):
            fixed.append({"method": method, "group": group, **score(s, fn(s))})
        for scenario, idx in snaps.groupby("scenario").groups.items():
            s = snaps.loc[idx]
            fixed.append({"method": method, "group": scenario, **score(s, fn(s))})

        score_fn, grid = SCORES[method]
        score_fn = partial(score_fn, fallback=fallback)
        v_curve = pr_curve(val, score_fn(val), grid).assign(method=method, data="validation")
        t_risk = score_fn(test)
        curves += [v_curve, pr_curve(test, t_risk, grid).assign(method=method, data="test")]
        for kind, targets in (("recall_24h", MATCH_RECALL), ("false_alert_rate", MATCH_FAR)):
            for target in targets:
                th = pick_threshold(v_curve, **{kind: target})
                row = {"method": method, "match": kind, "target": target, "threshold": th}
                if th is not None:
                    alert = t_risk >= th
                    row |= score(test, alert) | {f"ci_{k}": v for k, v in bootstrap(test, alert).items()}
                matched.append(row)
    return {"fixed": pd.DataFrame(fixed), "matched": pd.DataFrame(matched), "curves": pd.concat(curves),
            "n_snaps": len(snaps), "n_test_cycles": test.groupby(["customer_id", "cycle_index"]).ngroups}


def _ci(r, k) -> str:
    lo, hi = getattr(r, f"ci_{k}")
    return f"{getattr(r, k):.0%} ({lo:.0%}–{hi:.0%})"


def to_markdown(res: dict, name: str) -> str:
    f = res["fixed"]
    lines = [f"# مقارنة الطرق المرجعية ({name})", "",
             f"لقطات تقييم: {res['n_snaps']:,}. الهدف: نفاد الإنترنت العام قبل التجديد (من السجلات المرصودة). "
             "بيانات اصطناعية: النتائج للمقارنة بين الطرق وليست أداءً حقيقيًا.", "",
             "## 1. القاعدة الثابتة (80%، والمتوسط المتحرك > الرصيد)", "",
             "| الطريقة | البيانات | تنبيهات | Precision | تنبيهات خاطئة | Recall قبل 24 ساعة | Recall قبل النفاد | F1 (24h) | وسيط المهلة (ساعات) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in f[f.group.isin(["all", "test"])].itertuples():
        lines.append(f"| {r.method} | {'الكل' if r.group == 'all' else 'Test'} | {r.alerts} | {r.precision:.0%} | {r.false_alert_rate:.0%} "
                     f"| {r.recall_24h:.0%} | {r.recall_any:.0%} | {r.f1_24h:.2f} | {r.median_lead_hours:.0f} |")
    lines += ["", f"الأهداف: Recall قبل 24 ساعة ≥ {TARGETS['recall_24h']:.0%}، والتنبيهات الخاطئة ≤ {TARGETS['false_alert_rate']:.0%}.", "",
              "## 2. مقارنة عادلة عند نفس المستوى", "",
              f"العتبة تُختار على عملاء Validation، والنتيجة على آخر دورة لعملاء Test ({res['n_test_cycles']:,} دورة). "
              "بين القوسين فترة ثقة 95% بإعادة سحب العملاء (bootstrap).", "",
              "| الطريقة | الشرط | العتبة | تنبيهات خاطئة | Recall قبل 24 ساعة | Precision | وسيط المهلة |", "|---|---|---|---|---|---|---|"]
    for r in res["matched"].itertuples():
        cond = f"Recall ≥ {r.target:.0%}" if r.match == "recall_24h" else f"خاطئة ≤ {r.target:.0%}"
        if pd.isna(r.threshold):
            lines.append(f"| {r.method} | {cond} | — | ما فيه عتبة تحقق الشرط | | | |")
        else:
            lines.append(f"| {r.method} | {cond} | {r.threshold:g} | {_ci(r, 'false_alert_rate')} | {_ci(r, 'recall_24h')} "
                         f"| {_ci(r, 'precision')} | {r.median_lead_hours:.0f} |")
    lines += ["", "منحنى Precision-Recall الكامل في `pr_curves.csv` (كل عتبة: Validation وTest).", "",
              "## 3. حسب السيناريو (القاعدة الثابتة، كل البيانات)", "",
              "| السيناريو | الطريقة | دورات نفاد | تنبيهات خاطئة | Recall قبل 24 ساعة |", "|---|---|---|---|---|"]
    for r in f[~f.group.isin(["all", "test"])].sort_values(["group", "method"]).itertuples():
        lines.append(f"| {r.group} | {r.method} | {r.deficit_cycles} | {r.false_alert_rate:.0%} | {r.recall_24h:.0%} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    res = evaluate(args.name)
    out = OUTPUT_DIR / args.name
    text = to_markdown(res, args.name)
    (out / "evaluation.md").write_text(text, encoding="utf-8")
    res["curves"].to_csv(out / "pr_curves.csv", index=False)
    print(text)
    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
