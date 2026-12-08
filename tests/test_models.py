"""Phase 5 code: test-set isolation, prediction sanity, explanations, freeze integrity."""
import json

import numpy as np
import pandas as pd
import pytest

from takfi.features.model_features import ALL_FEATURES
from takfi.generator.config import load_config
from takfi.generator.run import generate
from takfi.models import dataset
from takfi.models import train as tr
from takfi.models.dataset import frozen_test_rows, rows, table_from


@pytest.fixture(scope="module")
def tables():
    return generate(load_config(n_customers=60))


@pytest.fixture(scope="module")
def table(tables):
    return table_from(tables)


def test_roles_are_separate_and_test_is_frozen(table):
    with pytest.raises(PermissionError):
        rows(table, "test")
    assert len(frozen_test_rows(table[table.role == "test"])) > 0
    by_role = table.groupby("role").customer_id.unique()
    fit = set().union(*[set(by_role[r]) for r in ("train", "validation", "calibration") if r in by_role])
    assert not fit & set(by_role["test"])
    assert set(by_role.get("validation_late", [])) <= set(by_role["validation"])


def test_development_table_on_disk_has_no_test_rows(tables, tmp_path, monkeypatch):
    run = tmp_path / "r"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"rule_overrides": {}}))
    monkeypatch.setattr(dataset, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(dataset, "load_run", lambda name: tables)
    dev = dataset.load_table("r")
    with pytest.raises(PermissionError):  # never without the frozen record
        dataset.load_test_table("r")
    sha = json.loads((run / "test_manifest.json").read_text())["sha256"]
    test = dataset.load_test_table("r", {"run": "r", "test_sha256": sha})
    assert set(dev.role) <= set(dataset.DEV_ROLES) and (test.role == "test").all() and len(test) > 0
    assert not set(dev.customer_id) & set(test.customer_id)  # no row of a test customer, any period
    with pytest.raises(PermissionError):  # a changed test file is refused
        dataset.load_test_table("r", {"run": "r", "test_sha256": "0" * 64})
    assert (run / "split_manifest.csv").exists() and json.loads((run / "split_manifest.json").read_text())["cutoff"]


def test_training_and_predictions_are_sane(table, tmp_path):
    cfg = tr.load_settings()
    train, valid = rows(table, "train"), rows(table, "validation")
    clf = tr.fit_classifier(train, valid, ALL_FEATURES, {**cfg["classifier"], "num_boost_round": 30}, 0)
    clf.save_model(str(tmp_path / "classifier.txt"))
    (tmp_path / "calibration.json").write_text(json.dumps({"x": [0.0, 0.5, 1.0], "y": [0.0, 0.4, 1.0]}))
    q = {**cfg["quantile"], "num_boost_round": 30}
    for kind in tr.KINDS:
        for a in (0.1, 0.5, 0.9):
            tr.fit_quantile(tr.uncensored(train, kind), tr.uncensored(valid, kind), kind, a, q, 0) \
                .save_model(str(tmp_path / f"quantile_{kind}_{a}.txt"))
    p = tr.predict(table[table.role != "test"].head(500), tmp_path)
    assert p.p_cal.between(0, 1).all() and p.p_raw.between(0, 1).all()
    for kind in tr.KINDS:
        assert (p[f"{kind}_p10"] <= p[f"{kind}_p50"]).all() and (p[f"{kind}_p50"] <= p[f"{kind}_p90"]).all()
        assert (p[f"{kind}_p10"] >= 0).all()


def test_quantile_training_rows_are_observed_and_uncensored(table):
    t = rows(table, "train")
    for kind in tr.KINDS:
        u = tr.uncensored(t, kind)
        assert u[f"{kind}_next_mb"].notna().all() and u[f"{kind}_next_ok"].all()
        # where kept, the observed usage IS the demand
        assert np.isclose(u[f"{kind}_next_mb"], u[f"{kind}_true_next_mb"]).mean() > 0.99
    # heavy customers are kept before they run out
    heavy = t[t.event_ahead]
    assert tr.uncensored(heavy, "general").shape[0] > 0.5 * len(heavy)


def test_explanations_name_every_feature_in_arabic(table):
    from takfi.models.explain import ARABIC, top_reasons
    cfg = tr.load_settings()
    clf = tr.fit_classifier(rows(table, "train"), rows(table, "validation"), ALL_FEATURES,
                            {**cfg["classifier"], "num_boost_round": 20}, 0)
    assert set(ARABIC) == set(ALL_FEATURES)
    r = top_reasons(clf, rows(table, "validation").head(1))
    assert all(x["push"] > 0 and x["text"] for x in r)


def test_freeze_hashes_notice_a_changed_model_file(tmp_path, monkeypatch):
    from takfi.evaluation import model_eval as me
    run = tmp_path / "r"
    (run / "model").mkdir(parents=True)
    for f in ("manifest.json", "split_manifest.csv", "split_manifest.json", "model_table_dev.parquet"):
        (run / f).write_text("x")
    for f in ("classifier.txt", "calibration.json", "quantile_general_0.5.txt", "predictions_dev.parquet"):
        (run / "model" / f).write_text("x")
    monkeypatch.setattr(me, "OUTPUT_DIR", tmp_path)
    before = me._hashes("r")
    assert {"model/classifier.txt", "model/predictions_dev.parquet", "run/split_manifest.csv",
            "src/takfi/features/model_features.py", "configs/model.yaml"} <= set(before)
    (run / "model" / "quantile_general_0.5.txt").write_text("changed")
    after = me._hashes("r")
    assert [k for k in before if before[k] != after[k]] == ["model/quantile_general_0.5.txt"]
    assert me.PRIMARY == ("model", "false_alert_rate", 0.10)
