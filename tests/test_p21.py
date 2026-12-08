"""P2.1: censoring-aware targets. Censored periods are imputed (>= served), lost records by a
separate unconditional draw, exact periods untouched, and no hidden column is ever read."""
import inspect

import numpy as np
import pandas as pd

from takfi.models import p21
from takfi.models.p21 import CENSORED, EXACT, LOST, LOST_NONE, LOWER, impute_customer

H = 6 * 3600 * 10**9


def _series(n=40):
    ps = np.arange(n, dtype=np.int64) * H
    used = np.tile([10.0, 20.0, 30.0, 40.0], n // 4)
    return ps, used


def test_exact_periods_untouched_and_censored_at_least_served():
    ps, used = _series()
    cens = np.zeros(len(ps), bool)
    cens[[30, 31, 33]] = True
    used = used.copy()
    used[30], used[31], used[33] = 5.0, 0.0, 35.0   # served in censored periods (lower bounds)
    out, flag = impute_customer(ps, used, cens, np.zeros(len(ps), bool), np.random.default_rng(0))
    ex = ~cens
    assert np.array_equal(out[ex], used[ex]) and (flag[ex] == EXACT).all()
    assert (out[cens] >= used[cens]).all()
    # same slot donors: period 30 is slot 2 (value 30), 31 slot 3 (40), 33 slot 1 (20 < 35 -> lower bound)
    assert out[30] == 30 and out[31] == 40
    assert out[33] == 35 and flag[33] == LOWER
    assert flag[30] == CENSORED and flag[31] == CENSORED


def test_lost_is_a_separate_unconditional_draw():
    ps, used = _series()
    lost = np.zeros(len(ps), bool)
    lost[[0, 29]] = True
    used = used.copy()
    used[lost] = 0
    out, flag = impute_customer(ps, used, np.zeros(len(ps), bool), lost, np.random.default_rng(0))
    assert flag[29] == LOST and out[29] == 20           # slot 1 donors are all 20
    assert flag[0] == LOST_NONE and np.isnan(out[0])     # no earlier donor: stays missing, never zero


def test_donors_only_from_the_past_and_recent_window():
    ps, used = _series(80)
    used = used.copy()
    used[:40] *= 100                                  # old regime, far in the past
    cens = np.zeros(len(ps), bool)
    cens[76] = True
    out, _ = impute_customer(ps, used, cens, np.zeros(len(ps), bool), np.random.default_rng(1), days=7)
    assert out[76] == used[72]                         # the last 7 days only (same slot, new regime)
    later = used.copy()
    later[77:] = 1e6                                   # the future never feeds the imputation
    out2, _ = impute_customer(ps, later, cens, np.zeros(len(ps), bool), np.random.default_rng(1), days=7)
    assert out2[76] == out[76]


def test_no_hidden_demand_in_operational_path():
    for fn in (p21.impute_customer, p21.impute_all, p21.imputed_windows, p21.censored_masks, p21.train):
        src = inspect.getsource(fn)
        assert "truth" not in src and "intent" not in src and "_demand_mb" not in src


def test_imputed_windows_missing_and_late():
    n = 12
    ps = pd.date_range("2025-01-01", periods=n, freq="6h")
    rec = pd.DataFrame({"customer_id": "c", "period_start": ps,
                        "record_available_at": list(ps + pd.Timedelta(hours=6))})
    rec.loc[5, "record_available_at"] = pd.Timestamp("2030-01-01")
    imp = pd.DataFrame({"imp_general": np.arange(n, dtype=float), "flag_general": np.int8(EXACT),
                        "imp_social": np.r_[np.ones(3), np.nan, np.ones(n - 4)], "flag_social": np.int8(EXACT)})
    imp.loc[2, "flag_general"] = CENSORED
    tab = pd.DataFrame({"customer_id": "c", "t": ps[[0, 0]], "role": ["train", "test"], "hours_left": [60.0, 60.0]})
    cfg = {"horizons_h": [12, 24]}
    out = p21.imputed_windows(rec, imp, tab, np.array([0, 0]), pd.Timestamp("2029-01-01"), cfg)
    assert out.cum_imp_general_12h.iloc[0] == 0 + 1
    assert out.cum_imp_general_24h.iloc[0] == 0 + 1 + 2 + 3 and np.isclose(out.imp_share_general_24h.iloc[0], 2 / 6)
    assert np.isnan(out.cum_imp_social_24h.iloc[0])                 # a lost period without donor
    assert np.isnan(out.cum_imp_general_renewal.iloc[0])            # train role: record 5 arrived after the cut
    assert out.cum_imp_general_renewal.iloc[1] == sum(range(10))   # not a fit role


def test_rescale_keeps_rank_dependence_and_path_shape():
    from scipy.stats import spearmanr

    from takfi.evaluation.p2_mc import dependence, rescale
    rng = np.random.default_rng(3)
    base = rng.gamma(2.0, 1.0, size=(300, 1, 1))
    paths = rng.gamma(2.0, 50.0, size=(300, 2 + 56, 2)) * base     # shared level: general/social dependent
    q = {"general": (2000.0, 5000.0, 9000.0), "social": (1000.0, 3000.0, 7000.0)}
    a = dependence(paths[:, 2:], 336.0)
    full = dependence(rescale(paths, 2, 56, q)[:, 2:], 336.0)      # window = whole future (hybrid_R)
    assert np.isclose(a["corr_gs_spearman"], full["corr_gs_spearman"])      # exactly unchanged
    out = rescale(paths, 2, 28, q)                                   # window = first part only (hybrid_7d)
    b = dependence(out[:, 2:], 336.0)
    assert abs(a["corr_gs_spearman"] - b["corr_gs_spearman"]) < 0.02        # only approximately
    assert np.isclose(a["lag1_daily_autocorr"], b["lag1_daily_autocorr"], atol=0.02)
    g0, g1 = paths[:, 2:28, 0].sum(1), out[:, 2:28, 0].sum(1)
    assert spearmanr(g0, g1).statistic > 0.999                                # ranks of the window kept


def test_p21_criteria_locked_before_results():
    import hashlib
    import json
    from pathlib import Path
    lock = Path("data/generated/n10000/p21/criteria_lock.json")
    if not lock.exists():
        return
    rec = json.loads(lock.read_text())
    assert hashlib.sha256(Path("configs/p21.yaml").read_bytes()).hexdigest() == rec["sha256"]
