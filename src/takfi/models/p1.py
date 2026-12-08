"""P1: rebuild the development table with the corrected data, then train versions B and C.

    uv run python -m takfi.models.p1 --name n10000 --step table      # build p1/model_table_dev.parquet
    uv run python -m takfi.models.p1 --name n10000 --step train      # versions B and C
    uv run python -m takfi.models.p1 --name n10000 --step ablation   # C minus each P1 group

A = the current model (data/generated/<run>/model/), never touched: its file hashes are recorded
in p1/A_reference.json and re-checked by every step.
B = same algorithm, settings and features as A, on the corrected data: balances (expired add-ons,
    late older records), labels known at the cutoff (immature cycles left out, not negatives),
    eligibility and target from what was known at t.
C = B + the P1 feature groups (features.model_features.P1_GROUPS).
Roles (by customer, stable hash): train_fit / train_es (early stopping) from train; validation
(model choice and thresholds); cal_fit (isotonic) / confirm (confirmation, once) from calibration;
validation_late (shift only). Only development customers are read (load_dev_run); never the test set.
"""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression

from takfi.features.model_features import ALL_FEATURES, FEATURES_C, P1_GROUPS
from takfi.generator.config import CONFIG_DIR
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import (DEV_FILE, DEV_ROLES, label_maturity, load_dev_run, run_catalogs,
                                  run_rule_overrides, sha256_file, split_groups, table_from)
from takfi.models.train import KINDS, _sample, load_settings

VERSIONS = {"B": ALL_FEATURES, "C": FEATURES_C}
# D (chosen on validation after the ablations): B's classifier unchanged (the P1 groups add nothing
# to it), quantile models on B's features + the "pattern" group (the only group that matters there)
FEATURES_D_QUANTILE = ALL_FEATURES + P1_GROUPS["pattern"]


def load_p1() -> dict:
    return yaml.safe_load((CONFIG_DIR / "p1.yaml").read_text(encoding="utf-8"))


def p1_dir(name: str):
    d = OUTPUT_DIR / name / "p1"
    d.mkdir(exist_ok=True)
    return d


def peak_mb() -> float:
    """Peak working set of this process (Windows), MB; NaN elsewhere."""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return float("nan")
        return c.PeakWorkingSetSize / 2**20
    except (AttributeError, OSError):
        return float("nan")


def _h01(cid: str, salt: str) -> float:
    return int(hashlib.sha256(f"{salt}:{cid}".encode()).hexdigest()[:12], 16) / 16**12


def p1_roles(table: pd.DataFrame, cfg: dict) -> pd.Series:
    """Finer roles inside the saved split (the split itself is unchanged)."""
    r = table.role.copy()
    ids = table.customer_id.unique()
    es = {c for c in ids if _h01(c, "p1-es") < cfg["roles"]["early_stopping_share"]}
    conf = {c for c in ids if _h01(c, "p1-confirm") < cfg["roles"]["confirm_share"]}
    r = r.where(r != "train", np.where(table.customer_id.isin(es), "train_es", "train_fit"))
    r = r.where(r != "calibration", np.where(table.customer_id.isin(conf), "confirm", "cal_fit"))
    return r


# ---------------------------------------------------------------- A reference
A_FILES = ("classifier.txt", "calibration.json", "predictions_dev.parquet", "experiment.json",
           *(f"quantile_{k}_{a}.txt" for k in KINDS for a in (0.1, 0.5, 0.9)))


def a_reference(name: str) -> dict:
    """Hashes of version A (current model and table). Written once, then only checked."""
    model = OUTPUT_DIR / name / "model"
    now = {f"model/{f}": sha256_file(model / f) for f in A_FILES}
    now["run/model_table_dev.parquet"] = sha256_file(OUTPUT_DIR / name / DEV_FILE)
    now["configs/model.yaml"] = sha256_file(CONFIG_DIR / "model.yaml")
    path = p1_dir(name) / "A_reference.json"
    if not path.exists():
        path.write_text(json.dumps({"recorded_at": datetime.now(timezone.utc).isoformat(), "hashes": now}, indent=2))
    ref = json.loads(path.read_text())["hashes"]
    changed = [k for k in ref if ref[k] != now.get(k)]
    if changed:
        raise SystemExit(f"version A changed: {changed}")
    return ref


# ---------------------------------------------------------------- table
def build_table(name: str) -> dict:
    t0 = time.time()
    a_reference(name)
    cfg = load_p1()
    groups, cut = split_groups(name)
    t = load_dev_run(name)
    cats = run_catalogs(name)
    subs = t["subscriptions"].merge(t["customers"], on="customer_id")
    plan_first = {r.customer_id: cats[r.operator].plans[r.plan_id].plan_before_addons for r in subs.itertuples()}
    fallback = run_rule_overrides(name).get("social_fallback_to_general", True)
    table = table_from(t, fallback, groups, cut, plan_first)
    table.attrs = {}
    table = table[table.role.isin(DEV_ROLES)].reset_index(drop=True)
    table = label_maturity(table, t["usage_records"], cut)
    table["p1_role"] = p1_roles(table, cfg)
    del t
    # the corrected table must keep the current split, snapshot by snapshot
    cur = pd.read_parquet(OUTPUT_DIR / name / DEV_FILE, columns=["customer_id", "t", "role"])
    m = cur.merge(table[["customer_id", "t", "role"]], on=["customer_id", "t"], how="outer", indicator=True,
                  suffixes=("_a", "_b"), validate="one_to_one")
    assert (m._merge == "both").all(), m._merge.value_counts().to_dict()
    assert (m.role_a == m.role_b).all(), "split changed"
    out = p1_dir(name) / "model_table_dev.parquet"
    table.to_parquet(out, index=False)
    fit = table.role.isin(["train", "validation", "calibration"])
    cyc = table[fit].groupby(["customer_id", "cycle_index"]).label_mature.first()
    info = {"rows": len(table), "seconds": round(time.time() - t0), "peak_mb": round(peak_mb()),
            "p1_roles": table.p1_role.value_counts().to_dict(),
            "fit_cycles": int(len(cyc)), "immature_fit_cycles": int((~cyc).sum()),
            "rows_eligible_at_t_not_old_eligible": int((table.eligible_at_t & table.already_event).sum()),
            "next_targets_unknown_at_cutoff": int((fit & table.general_next_mb.isna()).sum()),
            "sha256": sha256_file(out)}
    (p1_dir(name) / "table_info.json").write_text(json.dumps(info, indent=2))
    return info


def load_p1_table(name: str, columns=None) -> pd.DataFrame:
    t = pd.read_parquet(p1_dir(name) / "model_table_dev.parquet", columns=columns)
    assert set(t.role) <= set(DEV_ROLES)
    return t


def fit_rows(table: pd.DataFrame, role: str) -> pd.DataFrame:
    """Rows a version may learn from / be chosen on: mature labels, eligible with what was known at t."""
    return table[(table.p1_role == role) & table.label_mature & table.eligible_at_t]


# ---------------------------------------------------------------- training
def _fit(train, valid, features, target, params, rounds, es, seed):
    dtrain = lgb.Dataset(train[features], train[target])
    dvalid = lgb.Dataset(valid[features], valid[target], reference=dtrain)
    return lgb.train({**params, "seed": seed}, dtrain, rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(es, verbose=False)])


def train_version(name: str, version: str) -> dict:
    a_reference(name)
    settings, seed = load_settings(), load_settings()["seed"]
    feats = VERSIONS[version]
    out = p1_dir(name) / version
    out.mkdir(exist_ok=True)
    t0 = time.time()
    table = load_p1_table(name)
    table["y"] = table.target_at_t.astype(int)
    tr, es, cal = fit_rows(table, "train_fit"), fit_rows(table, "train_es"), fit_rows(table, "cal_fit")
    c = settings["classifier"]
    tr_s = _sample(tr, c["max_train_rows"], seed)
    clf = _fit(tr_s, es, feats, "y", c["params"], c["num_boost_round"], c["early_stopping"], seed)
    clf.save_model(str(out / "classifier.txt"))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(clf.predict(cal[feats]), cal.y)
    (out / "calibration.json").write_text(json.dumps({"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}))
    t_clf = time.time() - t0
    log = {"version": version, "features": feats, "n_features": len(feats),
           "rows": {"train_fit": len(tr), "train_used": len(tr_s), "train_es": len(es), "cal_fit": len(cal)},
           "classifier": {"best_iteration": clf.best_iteration, "seconds": round(t_clf)}}
    q = settings["quantile"]
    qlog = {}
    for kind in KINDS:
        ok = f"{kind}_next_ok"
        trq = _sample(tr[tr[ok]], q["max_train_rows"], seed)
        esq = es[es[ok]]
        for alpha in q["alphas"]:
            m = _fit(trq, esq, feats, f"{kind}_next_mb", {**q["params"], "alpha": alpha}, q["num_boost_round"],
                     q["early_stopping"], seed)
            m.save_model(str(out / f"quantile_{kind}_{alpha}.txt"))
            qlog[f"{kind}_{alpha}"] = {"best_iteration": m.best_iteration, "train_rows": len(trq)}
    log["quantile"] = qlog | {"seconds": round(time.time() - t0 - t_clf)}
    predict_version(table, out, feats).to_parquet(out / "predictions_dev.parquet", index=False)
    log["seconds_total"] = round(time.time() - t0)
    log["peak_mb_process"] = round(peak_mb())
    (out / "experiment.json").write_text(json.dumps(log, indent=2))
    return log


def train_d(name: str) -> dict:
    """Version D: copy B's classifier and calibration (byte-identical), fit the quantile models on
    FEATURES_D_QUANTILE with the same rows and settings as B and C."""
    import shutil
    a_reference(name)
    settings, seed = load_settings(), load_settings()["seed"]
    src, out = p1_dir(name) / "B", p1_dir(name) / "D"
    out.mkdir(exist_ok=True)
    for f in ("classifier.txt", "calibration.json"):
        shutil.copyfile(src / f, out / f)
    t0 = time.time()
    table = load_p1_table(name)
    tr, es = fit_rows(table, "train_fit"), fit_rows(table, "train_es")
    q, qlog = settings["quantile"], {}
    for kind in KINDS:
        ok = f"{kind}_next_ok"
        trq, esq = _sample(tr[tr[ok]], q["max_train_rows"], seed), es[es[ok]]
        for alpha in q["alphas"]:
            m = _fit(trq, esq, FEATURES_D_QUANTILE, f"{kind}_next_mb", {**q["params"], "alpha": alpha},
                     q["num_boost_round"], q["early_stopping"], seed)
            m.save_model(str(out / f"quantile_{kind}_{alpha}.txt"))
            qlog[f"{kind}_{alpha}"] = {"best_iteration": m.best_iteration, "train_rows": len(trq)}
    predict_version(table, out, ALL_FEATURES, FEATURES_D_QUANTILE).to_parquet(out / "predictions_dev.parquet", index=False)
    log = {"version": "D", "classifier": "copied from B", "classifier_sha256": sha256_file(out / "classifier.txt"),
           "quantile_features": FEATURES_D_QUANTILE, "quantile": qlog, "seconds_total": round(time.time() - t0),
           "peak_mb_process": round(peak_mb())}
    (out / "experiment.json").write_text(json.dumps(log, indent=2))
    return log


def predict_version(table: pd.DataFrame, model_dir, feats, qfeats=None) -> pd.DataFrame:
    clf = lgb.Booster(model_file=str(model_dir / "classifier.txt"))
    cal = json.loads((model_dir / "calibration.json").read_text())
    out = pd.DataFrame({"customer_id": table.customer_id, "t": table.t})
    out["p_raw"] = clf.predict(table[feats])
    out["p_cal"] = np.interp(out.p_raw.to_numpy(), cal["x"], cal["y"])
    for kind in KINDS:
        q = np.column_stack([lgb.Booster(model_file=str(model_dir / f"quantile_{kind}_{a}.txt")).predict(table[qfeats or feats])
                             for a in (0.1, 0.5, 0.9)])
        q = np.sort(np.clip(q, 0, None), axis=1)
        for i, a in enumerate(("p10", "p50", "p90")):
            out[f"{kind}_{a}"] = q[:, i]
    return out


def ablation(name: str) -> dict:
    """Classifier only: C, C minus each P1 group, and B's feature list, on the same sampled rows.
    Scores are computed by p1_compare (validation, paired bootstrap)."""
    a_reference(name)
    settings, seed, cfg = load_settings(), load_settings()["seed"], load_p1()
    out = p1_dir(name) / "ablation"
    out.mkdir(exist_ok=True)
    table = load_p1_table(name)
    table["y"] = table.target_at_t.astype(int)
    tr = _sample(fit_rows(table, "train_fit"), cfg["ablation"]["max_train_rows"], seed)
    es = fit_rows(table, "train_es")
    c = settings["classifier"]
    variants = {"C_full": FEATURES_C, **{f"C_minus_{g}": [f for f in FEATURES_C if f not in fs] for g, fs in P1_GROUPS.items()},
                "B_features": ALL_FEATURES}
    keep = table.p1_role.isin(["validation", "confirm"])
    preds = table.loc[keep, ["customer_id", "t"]].copy()
    log = {"train_rows": len(tr), "variants": {}}
    for v, feats in variants.items():
        t0 = time.time()
        m = _fit(tr, es, feats, "y", c["params"], c["num_boost_round"], c["early_stopping"], seed)
        preds[v] = m.predict(table.loc[keep, feats])
        log["variants"][v] = {"features": len(feats), "trees": m.best_iteration, "seconds": round(time.time() - t0)}
        print(v, log["variants"][v], flush=True)
    preds.to_parquet(out / "predictions_raw.parquet", index=False)
    log["peak_mb_process"] = round(peak_mb())
    (out / "ablation_train.json").write_text(json.dumps(log, indent=2))
    return log


def quantile_ablation(name: str) -> dict:
    """P50 of the next 6 hours (general and social): C, C minus each P1 group, B's list. Same sampled
    rows; pinball on validation (mature, uncensored), paired customer bootstrap against C."""
    a_reference(name)
    settings, seed, cfg = load_settings(), load_settings()["seed"], load_p1()
    q = settings["quantile"]
    table = load_p1_table(name)
    tr, es = fit_rows(table, "train_fit"), fit_rows(table, "train_es")
    val = table[(table.p1_role == "validation") & table.label_mature & ~table.already_event]
    variants = {"C_full": FEATURES_C, **{f"C_minus_{g}": [f for f in FEATURES_C if f not in fs] for g, fs in P1_GROUPS.items()},
                "B_features": ALL_FEATURES}
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    out = {}
    for kind in KINDS:
        ok = f"{kind}_next_ok"
        trq, esq, v = _sample(tr[tr[ok]], 300_000, seed), es[es[ok]], val[val[ok]]
        cust = v.customer_id.unique()
        ci = v.customer_id.map({c: i for i, c in enumerate(cust)}).to_numpy()
        W = rng.multinomial(len(cust), np.full(len(cust), 1 / len(cust)), size=300).astype(float)
        y = v[f"{kind}_next_mb"].to_numpy(float)
        res, boot = {}, {}
        for name_v, feats in variants.items():
            t0 = time.time()
            m = _fit(trq, esq, feats, f"{kind}_next_mb", {**q["params"], "alpha": 0.5}, q["num_boost_round"], q["early_stopping"], seed)
            d = y - m.predict(v[feats])
            pin = np.maximum(0.5 * d, -0.5 * d)
            per = np.bincount(ci, pin, len(cust)), np.bincount(ci, None, len(cust))
            boot[name_v] = (W @ per[0]) / (W @ per[1])
            res[name_v] = {"pinball_p50": float(pin.mean()), "trees": m.best_iteration, "seconds": round(time.time() - t0)}
            print(kind, name_v, res[name_v], flush=True)
        for name_v in variants:
            if name_v != "C_full":
                dd = boot[name_v] - boot["C_full"]
                lo, hi = np.quantile(dd, [0.025, 0.975])
                res[name_v]["minus_C_full"] = {"diff": float(res[name_v]["pinball_p50"] - res["C_full"]["pinball_p50"]),
                                               "ci95": [float(lo), float(hi)], "excludes_0": bool(lo > 0 or hi < 0)}
        out[kind] = res
    (p1_dir(name) / "ablation" / "quantile_ablation.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--step", choices=["table", "train", "ablation", "qablation", "train_d"], required=True)
    parser.add_argument("--versions", default="B,C")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.step == "table":
        print(json.dumps(build_table(args.name), indent=2))
    elif args.step == "train":
        for v in args.versions.split(","):
            print(json.dumps({k: x for k, x in train_version(args.name, v).items() if k != "features"}, indent=2), flush=True)
    elif args.step == "train_d":
        print(json.dumps({k: x for k, x in train_d(args.name).items() if k != "quantile_features"}, indent=2))
    elif args.step == "ablation":
        print(json.dumps(ablation(args.name), indent=2))
    else:
        print(json.dumps(quantile_ablation(args.name), indent=2))


if __name__ == "__main__":
    main()
