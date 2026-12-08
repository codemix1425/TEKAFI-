"""Final evaluation of the chosen version D on the test customers: built, frozen, opened ONCE.

    uv run python -m takfi.evaluation.final_d --name n10000 --step build-test   # corrected test table + hash
    uv run python -m takfi.evaluation.final_d --name n10000 --step freeze       # hashes + validation thresholds
    uv run python -m takfi.evaluation.final_d --name n10000 --step final        # opens the test set once

Why a new path: model_eval --final freezes version A on the table built before P0/P1. D (p1/selection.json)
needs the test snapshots built with the SAME corrected code as its development table (p1.build_table).
- build-test writes p1/model_table_test.parquet and its sha256 (p1/test_manifest.json). It prints only
  counts; no label, metric or prediction is computed.
- freeze chooses every threshold on validation (mature labels, event not yet happened), for D, the tuned
  3-day moving average and the 80% rule, at the same conditions as model.yaml, and checks that D's
  primary threshold equals the one in selection.json. Everything the result depends on is hashed.
- final refuses if anything changed or if it already ran; it writes p1/final_lock_d.json BEFORE reading
  a test row. Thresholds are used as frozen; nothing is chosen on the test set.
Scope: the alert classifier and the next-6-hour quantiles. Demand to renewal (qimp, P2.1) and the Monte
Carlo / hybrid_7d deficit estimate stay validation-only results.
Synthetic data: methods are compared on OUR simulation, this is not real-world performance.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from takfi.evaluation.metrics import cycle_alerts, pick_threshold, pr_curve, score
from takfi.features.model_features import ALL_FEATURES
from takfi.generator.config import ROOT
from takfi.generator.run import OUTPUT_DIR
from takfi.models.baselines import SCORES, usage_share_score
from takfi.models.dataset import run_catalogs, run_rule_overrides, sha256_file, split_groups, table_from
from takfi.models.p1 import FEATURES_D_QUANTILE, load_p1, load_p1_table, p1_dir, predict_version
from takfi.models.train import KINDS, PROB_GRID, load_settings

TEST_FILE, TEST_MANIFEST = "model_table_test.parquet", "test_manifest.json"
FROZEN, LOCK = "frozen_d.json", "final_lock_d.json"
PRIMARY = ("model", "false_alert_rate", 0.10)  # approved: false alerts <= 10% (p1.yaml far_cap)
CODE = [
    "src/takfi/catalog.py", "src/takfi/engine/allowance.py", "src/takfi/features/snapshot.py",
    "src/takfi/features/model_features.py", "src/takfi/evaluation/labels.py", "src/takfi/evaluation/splits.py",
    "src/takfi/evaluation/metrics.py", "src/takfi/evaluation/final_d.py", "src/takfi/models/dataset.py",
    "src/takfi/models/p1.py", "src/takfi/models/train.py", "src/takfi/models/baselines.py",
    "configs/model.yaml", "configs/p1.yaml", "configs/generator.yaml", "configs/scenarios.yaml",
]
D_FILES = ["classifier.txt", "calibration.json", "predictions_dev.parquet",
           *(f"quantile_{k}_{a}.txt" for k in KINDS for a in (0.1, 0.5, 0.9))]


# ---------------------------------------------------------------- build
def _load_test_run(name: str, ids: list[str]) -> dict[str, pd.DataFrame]:
    """The raw tables of the test customers only (to build their snapshots; nothing is scored here)."""
    import pyarrow.parquet as pq
    root, tables = OUTPUT_DIR / name, {}
    for sub, prefix in (("observed", ""), ("truth", "truth_")):
        for path in sorted((root / sub).glob("*.parquet")):
            has_id = "customer_id" in pq.read_schema(path).names
            tables[prefix + path.stem] = pd.read_parquet(path, filters=[("customer_id", "in", ids)] if has_id else None)
    return tables


def build_test(name: str) -> dict:
    out = p1_dir(name)
    if (out / TEST_MANIFEST).exists():
        raise SystemExit(f"{out / TEST_MANIFEST} exists: the test table is built once")
    groups, cut = split_groups(name)
    ids = sorted(groups.index[groups == "test"])
    t = _load_test_run(name, ids)
    cats = run_catalogs(name)
    subs = t["subscriptions"].merge(t["customers"], on="customer_id")
    plan_first = {r.customer_id: cats[r.operator].plans[r.plan_id].plan_before_addons for r in subs.itertuples()}
    fallback = run_rule_overrides(name).get("social_fallback_to_general", True)
    table = table_from(t, fallback, groups, cut, plan_first)
    table.attrs = {}
    table = table[table.role == "test"].reset_index(drop=True)
    assert table.customer_id.isin(ids).all()
    table["label_mature"] = True  # scored after the fact (as validation_late)
    table.to_parquet(out / TEST_FILE, index=False)
    info = {"file": TEST_FILE, "sha256": sha256_file(out / TEST_FILE), "customers": int(table.customer_id.nunique()),
            "rows": len(table), "built_at": datetime.now(timezone.utc).isoformat(),
            "note": "built with the corrected (P1) code; only counts were read"}
    (out / TEST_MANIFEST).write_text(json.dumps(info, indent=2))
    return info


# ---------------------------------------------------------------- shared
def _risks(df: pd.DataFrame) -> dict[str, tuple[pd.Series, np.ndarray]]:
    return {"model": (df.p_cal, PROB_GRID),
            "moving_average_3d": (df.proj_3d.astype(float).fillna(0), SCORES["moving_average_3d"][1]),
            "alert_80": (usage_share_score(df), SCORES["alert_80"][1])}


def _conditions(settings: dict) -> list[tuple[str, float]]:
    return [("recall_24h", x) for x in settings["match_recall_24h"]] + \
           [("false_alert_rate", x) for x in settings["match_false_alert_rate"]]


def _validation(name: str) -> pd.DataFrame:
    t = load_p1_table(name)
    t = t[(t.p1_role == "validation") & t.label_mature & ~t.already_event].reset_index(drop=True)
    p = pd.read_parquet(p1_dir(name) / "D" / "predictions_dev.parquet")
    return t.merge(p, on=["customer_id", "t"], how="left", validate="one_to_one")


def choose_thresholds(val: pd.DataFrame, settings: dict) -> dict:
    out = {}
    for method, (risk, grid) in _risks(val).items():
        curve = pr_curve(val, risk, grid)
        for kind, target in _conditions(settings):
            out[(method, kind, target)] = pick_threshold(curve, **{kind: target})
    return out


def _hashes(name: str) -> dict:
    run, p1 = OUTPUT_DIR / name, p1_dir(name)
    files = {f"p1/D/{f}": p1 / "D" / f for f in D_FILES}
    files |= {f"p1/{f}": p1 / f for f in ("model_table_dev.parquet", "selection.json", TEST_MANIFEST)}
    files |= {f"run/{f}": run / f for f in ("manifest.json", "split_manifest.csv", "split_manifest.json")}
    files |= {c: ROOT / c for c in CODE}
    files |= {f"catalog/{p.parent.name}/{p.name}": p for p in sorted((ROOT / "data" / "catalog").glob("*/*"))}
    return {k: sha256_file(v) for k, v in files.items()}


def _environment() -> dict:
    import platform
    import lightgbm
    import sklearn
    return {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def _keys(th: dict) -> list[dict]:
    return [{"method": m, "match": k, "target": x, "threshold": v} for (m, k, x), v in th.items()]


# ---------------------------------------------------------------- freeze
def freeze(name: str) -> dict:
    p1 = p1_dir(name)
    if (p1 / LOCK).exists():
        raise SystemExit("the final evaluation already ran: freezing again is refused")
    manifest = json.loads((p1 / TEST_MANIFEST).read_text())
    if sha256_file(p1 / TEST_FILE) != manifest["sha256"]:
        raise SystemExit("test file differs from its manifest")
    settings = load_settings()
    th = choose_thresholds(_validation(name), settings)
    approved = json.loads((p1 / "selection.json").read_text())["thresholds"]["D"]
    if th[PRIMARY] != approved:
        raise SystemExit(f"D's primary threshold on validation is {th[PRIMARY]}, selection.json says {approved}")
    frozen = {"run": name, "version": "D", "frozen_at": datetime.now(timezone.utc).isoformat(),
              "hashes": _hashes(name), "test_sha256": manifest["sha256"], "environment": _environment(),
              "classifier_features": ALL_FEATURES, "quantile_features": FEATURES_D_QUANTILE,
              "settings": settings, "p1_settings": load_p1(), "thresholds": _keys(th),
              "primary_alert": {"method": PRIMARY[0], "match": PRIMARY[1], "target": PRIMARY[2], "threshold": th[PRIMARY]}}
    (p1 / FROZEN).write_text(json.dumps(frozen, indent=2, default=str))
    return frozen


def check(name: str) -> dict:
    p1 = p1_dir(name)
    if (p1 / LOCK).exists():
        raise SystemExit(f"the final evaluation already ran ({p1 / LOCK}): the test set opens once")
    if not (p1 / FROZEN).exists():
        raise SystemExit(f"freeze first: uv run python -m takfi.evaluation.final_d --name {name} --step freeze")
    frozen = json.loads((p1 / FROZEN).read_text())
    now = _hashes(name)
    changed = sorted(k for k in set(now) | set(frozen["hashes"]) if now.get(k) != frozen["hashes"].get(k))
    if changed:
        raise SystemExit(f"changed after freezing: {changed}")
    if sha256_file(p1 / TEST_FILE) != frozen["test_sha256"]:
        raise SystemExit("test file changed after freezing")
    if frozen["settings"] != load_settings() or frozen["p1_settings"] != load_p1():
        raise SystemExit("settings changed after freezing")
    return frozen


# ---------------------------------------------------------------- final
def _per_customer_cycles(df: pd.DataFrame, alert: pd.Series) -> pd.DataFrame:
    c = cycle_alerts(df, alert)
    had, al = c.event_at.notna(), c.first_alert_at.notna()
    return pd.DataFrame({"customer_id": c.customer_id, "alerted": al, "had": had, "caught": had & al,
                         "caught_24": had & al & (c.lead_hours >= 24)}).groupby("customer_id").sum()


def _boot_metrics(per: pd.DataFrame, W: np.ndarray) -> dict[str, np.ndarray]:
    s = W @ per[["alerted", "had", "caught", "caught_24"]].to_numpy(float)
    al, had = np.maximum(s[:, 0], 1), np.maximum(s[:, 1], 1)
    return {"false_alert_rate": 1 - s[:, 2] / al, "recall_24h": s[:, 3] / had, "precision": s[:, 2] / al}


def _ci(a: np.ndarray) -> list[float]:
    return [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]


def compare(ev: pd.DataFrame, th: dict, settings: dict, resamples: int = 1000, seed: int = 0) -> dict:
    """Every method at every frozen threshold, customer-bootstrap intervals, and paired differences
    model - moving average (same resample) at each condition."""
    cust = np.array(sorted(ev.customer_id.unique()))
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(cust), np.full(len(cust), 1 / len(cust)), size=resamples).astype(float)
    risks, res, boots = _risks(ev), [], {}
    for (method, kind, target), thr in th.items():
        row = {"method": method, "match": kind, "target": target, "threshold": thr}
        if thr is not None:
            alert = risks[method][0] >= thr
            row |= score(ev, alert)
            per = _per_customer_cycles(ev, alert).reindex(cust).fillna(0)
            b = _boot_metrics(per, W)
            boots[(method, kind, target)] = b
            row |= {f"ci_{k}": _ci(v) for k, v in b.items()}
        res.append(row)
    diffs = []
    for kind, target in _conditions(settings):
        a, b = boots.get(("model", kind, target)), boots.get(("moving_average_3d", kind, target))
        if a is None or b is None:
            continue
        for k in ("false_alert_rate", "recall_24h"):
            d = a[k] - b[k]
            lo, hi = np.quantile(d, [0.025, 0.975])
            diffs.append({"match": kind, "target": target, "metric": k, "diff_mean": round(float(d.mean()), 4),
                          "ci95": [round(float(lo), 4), round(float(hi), 4)], "excludes_0": bool(lo > 0 or hi < 0)})
    return {"rows": res, "model_minus_moving_average": diffs}


def calibration(ev: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    y = ev.event_ahead.astype(int)
    stats = {"brier_raw": brier_score_loss(y, ev.p_raw), "brier_calibrated": brier_score_loss(y, ev.p_cal),
             "brier_base_rate": brier_score_loss(y, np.full(len(ev), y.mean())),
             "average_precision": average_precision_score(y, ev.p_cal)}
    bins = pd.cut(ev.p_cal, np.linspace(0, 1, 11), include_lowest=True)
    rel = ev.groupby(bins, observed=True).agg(n=("p_cal", "size"), predicted=("p_cal", "mean"), observed=("event_ahead", "mean"))
    stats["ece"] = float((rel.n * (rel.predicted - rel.observed).abs()).sum() / rel.n.sum())
    return stats, rel.reset_index()


def quantiles(ev: pd.DataFrame) -> list[dict]:
    out = []
    for kind in KINDS:
        d = ev[ev[f"{kind}_next_ok"] & ev[f"{kind}_next_mb"].notna()]
        y = d[f"{kind}_next_mb"].to_numpy(float)
        row = {"kind": kind, "rows": len(d)}
        for a, q in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
            e = y - d[f"{kind}_{q}"].to_numpy(float)
            row[f"pinball_{q}"] = float(np.mean(np.maximum(a * e, (a - 1) * e)))
        row["coverage_p10_p90"] = float(((y >= d[f"{kind}_p10"]) & (y <= d[f"{kind}_p90"])).mean())
        row["mae_p50"] = float(np.abs(y - d[f"{kind}_p50"]).mean())
        out.append(row)
    return out


def segments(ev: pd.DataFrame, th: dict) -> list[dict]:
    seg = {f"scenario: {s}": ev.scenario == s for s in sorted(ev.scenario.unique())}
    seg["high volatility (cv >= 0.6)"] = ev.cv >= 0.6
    seg["cold start (tenure < 60 days at start)"] = ev.tenure_at_start < 60
    seg["short own history (< 3 full days in 28)"] = ev.history_days_full < 3
    out = []
    for method, (risk, _) in _risks(ev).items():
        thr = th[(method, "false_alert_rate", 0.10)]
        if thr is None:
            continue
        alert = risk >= thr
        for s, m in seg.items():
            if m.any():
                out.append({"segment": s, "method": method, **score(ev[m], alert[m])})
    return out


NAMES = {"model": "النموذج D", "moving_average_3d": "المتوسط المتحرك 3 أيام (مضبوط)", "alert_80": "قاعدة 80% (مضبوطة)"}


def _cond(kind: str, target: float) -> str:
    return f"Recall 24h ≥ {target:.0%}" if kind == "recall_24h" else f"خاطئة ≤ {target:.0%}"


def _fmt(r: dict, k: str) -> str:
    lo, hi = r[f"ci_{k}"]
    return f"{r[k]:.0%} ({lo:.0%}–{hi:.0%})"


def report(name: str, res: dict) -> str:
    ev = res["test"]
    L = [f"# التقييم النهائي على Test — النسخة D ({name})", "",
         f"فُتح مرة واحدة في {res['opened_at']}. العتبات كلها مجمّدة من Validation (`p1/{FROZEN}`). "
         f"{ev['customers']:,} عميل، {ev['cycles']:,} دورة (الدورة 3 لعملاء Test). الهدف: نفاد الإنترنت العام قبل التجديد. "
         "**بيانات اصطناعية: المقارنة بين الطرق على محاكاتنا، وليست أداءً في الواقع.**", "",
         "## 1. المقارنة عند نفس المستوى", "",
         "بين القوسين فترة ثقة 95% (bootstrap على العملاء، 1,000 إعادة).", "",
         "| الطريقة | الشرط | العتبة | تنبيهات خاطئة | Recall قبل 24 ساعة | Precision | F1 (24h) | وسيط المهلة (ساعة) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in sorted(res["comparison"]["rows"], key=lambda r: (r["match"], r["target"], r["method"])):
        if r["threshold"] is None:
            L.append(f"| {NAMES[r['method']]} | {_cond(r['match'], r['target'])} | — | ما فيه عتبة تحقق الشرط على Validation | | | | |")
            continue
        L.append(f"| {NAMES[r['method']]} | {_cond(r['match'], r['target'])} | {r['threshold']:g} | {_fmt(r, 'false_alert_rate')} | "
                 f"{_fmt(r, 'recall_24h')} | {_fmt(r, 'precision')} | {r['f1_24h']:.2f} | {r['median_lead_hours']:.0f} |")
    L += ["", "### الفرق: النموذج − المتوسط المتحرك (نفس إعادة العينة)", "",
          "| الشرط | المقياس | الفرق | فترة 95% | دال؟ |", "|---|---|---|---|---|"]
    for d in res["comparison"]["model_minus_moving_average"]:
        L.append(f"| {_cond(d['match'], d['target'])} | {d['metric']} | {d['diff_mean']:+.1%} | "
                 f"{d['ci95'][0]:+.1%} – {d['ci95'][1]:+.1%} | {'نعم' if d['excludes_0'] else 'لا'} |")
    c = res["calibration"]
    L += ["", "## 2. المعايرة", "",
          f"Brier الخام {c['brier_raw']:.4f}، بعد Isotonic {c['brier_calibrated']:.4f}، مرجع النسبة العامة {c['brier_base_rate']:.4f}. "
          f"ECE = {c['ece']:.3f}. AP = {c['average_precision']:.3f}.", "",
          "| الاحتمال | لقطات | المتوقع | الفعلي |", "|---|---|---|---|"]
    L += [f"| {r['p_cal']} | {r['n']:,} | {r['predicted']:.2f} | {r['observed']:.2f} |" for r in res["reliability"]]
    L += ["", "## 3. كمّيات الـ6 ساعات القادمة (فترات غير مراقَبة)", "",
          "| النوع | فترات | Pinball P10 | P50 | P90 | تغطية P10–P90 (الهدف 80%) | MAE P50 |", "|---|---|---|---|---|---|---|"]
    L += [f"| {q['kind']} | {q['rows']:,} | {q['pinball_p10']:.1f} | {q['pinball_p50']:.1f} | {q['pinball_p90']:.1f} | "
          f"{q['coverage_p10_p90']:.0%} | {q['mae_p50']:.1f} |" for q in res["quantiles"]]
    L += ["", "## 4. حسب الشريحة (كل طريقة عند عتبة «خاطئة ≤ 10%»)", "",
          "| الشريحة | دورات نفاد | النموذج: خاطئة / Recall 24h | المتوسط: خاطئة / Recall 24h | 80%: خاطئة / Recall 24h |", "|---|---|---|---|---|"]
    seg = pd.DataFrame(res["segments"])
    for s, g in seg.groupby("segment", sort=False):
        by = g.set_index("method")
        cell = lambda m: f"{by.at[m, 'false_alert_rate']:.0%} / {by.at[m, 'recall_24h']:.0%}" if m in by.index else "—"
        L.append(f"| {s} | {int(by.event_cycles.iloc[0])} | {cell('model')} | {cell('moving_average_3d')} | {cell('alert_80')} |")
    L += ["", "الشرائح الصغيرة (أقل من 30 دورة نفاد) تذبذبها عالٍ.", "",
          "## حدود", "",
          "- الطلب حتى التجديد (qimp) وتقدير العجز (hybrid_7d) نتائج Validation فقط، ولم تُقيَّم هنا.",
          "- القواعد المفترضة (fallback وترتيب الخصم) في `docs/rules_verification.md`.",
          "- التنبيه بعد وقوع الحدث يُحسب متأخرًا (فائت)."]
    return "\n".join(L)


def dryrun(name: str) -> str:
    """The whole final report on VALIDATION rows (optimistic: thresholds chosen there), to catch code
    errors before the one-time test run. Never reads the test file."""
    val = _validation(name)
    th = choose_thresholds(val, load_settings())
    cal, rel = calibration(val)
    out = {"opened_at": "DRY RUN on validation", "test": {"customers": int(val.customer_id.nunique()),
           "cycles": int(val.groupby(["customer_id", "cycle_index"]).ngroups), "snapshots": len(val)},
           "comparison": compare(val, th, load_settings(), resamples=200), "calibration": cal,
           "reliability": [{"p_cal": str(r.p_cal), "n": int(r.n), "predicted": float(r.predicted), "observed": float(r.observed)}
                           for r in rel.itertuples()],
           "quantiles": quantiles(val), "segments": segments(val, th)}
    json.dumps(out, default=str)
    return report(name, out)


def final(name: str) -> dict:
    frozen = check(name)  # before any test row is read
    p1 = p1_dir(name)
    opened = datetime.now(timezone.utc).isoformat()
    (p1 / LOCK).write_text(json.dumps({"run": name, "opened_at": opened,
                                       "frozen_sha256": sha256_file(p1 / FROZEN)}, indent=2))
    test = pd.read_parquet(p1 / TEST_FILE)
    if sha256_file(p1 / TEST_FILE) != frozen["test_sha256"]:
        raise SystemExit("test file changed")
    preds = predict_version(test, p1 / "D", ALL_FEATURES, FEATURES_D_QUANTILE)
    test = test.merge(preds, on=["customer_id", "t"], how="left", validate="one_to_one")
    ev = test[~test.already_event].reset_index(drop=True)
    th = {(r["method"], r["match"], r["target"]): r["threshold"] for r in frozen["thresholds"]}
    settings = load_settings()
    cal, rel = calibration(ev)
    out = {"opened_at": opened, "frozen_at": frozen["frozen_at"],
           "test": {"customers": int(ev.customer_id.nunique()), "cycles": int(ev.groupby(["customer_id", "cycle_index"]).ngroups),
                    "snapshots": len(ev)},
           "comparison": compare(ev, th, settings), "calibration": cal,
           "reliability": [{"p_cal": str(r.p_cal), "n": int(r.n), "predicted": float(r.predicted), "observed": float(r.observed)}
                           for r in rel.itertuples()],
           "quantiles": quantiles(ev), "segments": segments(ev, th)}
    (p1 / "final_d.json").write_text(json.dumps(out, indent=2, default=str))
    (p1 / "evaluation_final_d.md").write_text(report(name, out), encoding="utf-8")
    test[["customer_id", "t", "cycle_index", "p_raw", "p_cal", *(f"{k}_{q}" for k in KINDS for q in ("p10", "p50", "p90"))]] \
        .to_parquet(p1 / "predictions_test_d.parquet", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--step", choices=["build-test", "dryrun", "freeze", "final"], required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.step == "dryrun":
        print(dryrun(args.name))
    elif args.step == "build-test":
        print(json.dumps(build_test(args.name), indent=2))
    elif args.step == "freeze":
        f = freeze(args.name)
        print(json.dumps({"hashed_files": len(f["hashes"]), "primary_alert": f["primary_alert"],
                          "thresholds": f["thresholds"]}, indent=2, default=str))
    else:
        final(args.name)
        print((p1_dir(args.name) / "evaluation_final_d.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
