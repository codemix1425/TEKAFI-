"""P2: horizon targets (missing is never zero, censoring, caps at renewal), monotone horizon
probabilities, discrete-time hazard, and the rank-preserving rescaling of Monte Carlo paths."""
import numpy as np
import pandas as pd
import pytest

from takfi.evaluation.p2_mc import rank_targets, rescale
from takfi.models.p2 import FEATURES, hazard_cdf, horizon_targets, monotone_cdf, person_periods, stack

T0 = pd.Timestamp("2025-01-01")
CFG = {"horizons_h": [6, 12, 24], "hazard_intervals_h": [0, 6, 12, 24]}


def _records(n=10, lost=(), zero_general=(), late=()):
    ps = pd.date_range(T0, periods=n, freq="6h")
    avail = pd.Series(ps + pd.Timedelta(hours=6))
    for i in lost:
        avail[i] = pd.NaT
    for i in late:
        avail[i] = pd.Timestamp("2030-01-01")
    gb = np.full(n, 1000.0)
    for i in zero_general:
        gb[i:] = 0
    return pd.DataFrame({"customer_id": "c1", "period_start": ps, "record_available_at": avail,
                         "general_balance_mb": gb, "social_balance_mb": 500.0,
                         "general_used_mb": np.arange(1, n + 1) * 10.0, "social_used_mb": 1.0,
                         "general_demand_mb": np.arange(1, n + 1) * 10.0 + 5, "social_demand_mb": 1.0})


def _snaps(idx, hours_left, role="train", event_at=pd.NaT):
    rec_t = pd.date_range(T0, periods=10, freq="6h")
    return pd.DataFrame({"customer_id": "c1", "t": rec_t[idx], "role": role, "hours_left": hours_left,
                         "event_at": event_at, "social_unlimited": False, "social_fallback": True})


def _targets(rec, tab, idx, cut=pd.Timestamp("2029-01-01")):
    return horizon_targets(rec, tab, np.asarray(idx), cut, CFG)


def test_lost_record_is_missing_not_zero():
    rec = _records(lost=(3,))
    out = _targets(rec, _snaps([0, 4], [60.0, 36.0]), [0, 4])
    r0, r4 = out.iloc[0], out.iloc[1]
    assert r0.status_general_12h == "ok" and r0.cum_general_12h == 10 + 20     # records 0, 1
    assert r0.status_general_24h == "missing" and np.isnan(r0.cum_general_24h)  # covers record 3
    assert r4.status_general_24h == "ok" and r4.cum_general_24h == 50 + 60 + 70 + 80
    # hidden demand stays available for diagnostics
    assert r0.true_general_24h == 15 + 25 + 35 + 45


def test_censored_when_balance_reaches_zero():
    out = _targets(_records(zero_general=(2,)), _snaps([0], [60.0]), [0])
    r = out.iloc[0]
    assert r.status_general_12h == "ok" and r.status_general_24h == "censored"
    assert r.status_social_24h == "ok"           # social balance is still 500: social usage not capped


def test_window_capped_at_renewal_and_labels_monotone():
    ev = T0 + pd.Timedelta(hours=9)
    out = _targets(_records(), _snaps([0, 0], [18.0, 18.0], event_at=[ev, pd.NaT]), [0, 0])
    r = out.iloc[0]
    assert r.cum_general_24h == r.cum_general_renewal == 10 + 20 + 30   # 18 h = 3 periods, not 4
    assert [r.y_6h, r.y_12h, r.y_24h, r.y_renewal] == [False, True, True, True]
    assert not out.iloc[1][["y_6h", "y_12h", "y_24h", "y_renewal"]].any()  # no exhaustion = never


def test_late_record_missing_only_for_fit_roles():
    rec = _records(late=(1,))
    tab = pd.concat([_snaps([0], [60.0], role="train"), _snaps([0], [60.0], role="test")], ignore_index=True)
    out = _targets(rec, tab, [0, 0])
    assert out.iloc[0].status_general_12h == "missing" and out.iloc[1].status_general_12h == "ok"


def test_window_never_crosses_customers():
    rec = _records(n=4)
    with pytest.raises(AssertionError):
        _targets(rec, _snaps([2], [60.0]), [2])


def test_monotone_cdf():
    F = np.array([[0.5, 0.3, 0.9, 0.6], [0.1, 0.2, 0.3, 0.4]])
    p_ren = np.array([0.6, 0.4])
    hl = np.array([100.0, 10.0])
    G = monotone_cdf(F.copy(), p_ren, hl, [6, 12, 24, np.inf])
    assert (np.diff(G, axis=1) >= 0).all() and (G <= p_ren[:, None] + 1e-12).all()
    assert np.allclose(G[1, 1:], 0.4)            # horizons past renewal (10 h) = P(before renewal)
    assert np.allclose(G[0], [0.5, 0.5, 0.6, 0.6])


def test_person_periods():
    df = pd.DataFrame({"T_obs": [3.0, 15.0, np.nan, -2.0], "hours_left": [100.0, 100.0, 20.0, 100.0]})
    pp = person_periods(df, CFG)
    # row 0: event in [0,6): one row, y=1; row 1: [0,6),[6,12) y=0, [12,24) y=1
    # row 2: at risk until renewal (20 h): intervals 0, 6, 12 (last truncated to 20), no event
    # row 3: event already happened (unseen at t): first interval, y=1
    assert len(pp) == 1 + 3 + 3 + 1
    assert pp.y.sum() == 3
    last = pp[(pp.hours_left == 20.0) & (pp.iv_start == 12.0)]
    assert last.iv_len.iloc[0] == 8.0 and last.y.iloc[0] == 0


class _ConstHazard:
    def __init__(self, h):
        self.h = h

    def predict(self, x):
        return np.full(len(x), self.h)


def test_hazard_cdf_survival():
    df = pd.DataFrame(0.0, index=range(2), columns=FEATURES).assign(hours_left=[24.0, 9.0])
    F = hazard_cdf(_ConstHazard(0.2), df, CFG, np.array([0, 6, 9, 12, 24, 1e9], float))
    assert np.allclose(F[:, 0], 0) and (np.diff(F, axis=1) >= -1e-12).all()
    assert np.isclose(F[0, -1], 1 - 0.8 ** 3)     # three intervals before renewal
    assert np.isclose(F[0, 3], 1 - 0.8 ** 2)
    assert np.isclose(F[1, 1], 0.2) and np.isclose(F[1, -1], F[1, 2])   # nothing after renewal (9 h)
    assert np.isclose(F[1, 2], 1 - 0.8 * 0.8 ** 1)  # the second interval runs 6..9 h, full hazard


def test_stack_caps_horizon():
    df = pd.DataFrame({"hours_left": [10.0, 100.0]})
    s = stack(df, [6, 24])
    assert (s.h_eff <= s.hours_left).all() and len(s) == 6
    assert set(s[s.h_tag == -1].h_frac) == {1.0}


def test_rank_targets_and_rescale_keep_order_and_pairing():
    rng = np.random.default_rng(0)
    n, npend, nf = 400, 2, 12
    paths = rng.gamma(2.0, 50.0, size=(n, npend + nf, 2))
    paths[:5, npend:, 0] = 0                   # zero future demand stays zero
    q = {"general": (300.0, 600.0, 900.0), "social": (100.0, 200.0, 400.0)}
    out = rescale(paths, npend, nf, q)
    assert np.array_equal(out[:, :npend], paths[:, :npend])          # pending periods untouched
    for i, k in enumerate(("general", "social")):
        before, after = paths[:, npend:, i].sum(1), out[:, npend:, i].sum(1)
        pos = before > 0
        assert np.array_equal(np.argsort(before[pos], kind="stable"), np.argsort(after[pos], kind="stable"))
        assert np.allclose(np.quantile(after[pos], [0.1, 0.5, 0.9]), q[k], rtol=0.05)
        # shape inside each path kept: per-period shares unchanged
        sh_b = paths[pos, npend:, i] / before[pos, None]
        sh_a = out[pos, npend:, i] / after[pos, None]
        assert np.allclose(sh_b, sh_a)
    assert (out[:5, npend:, 0] == 0).all()
    v = rank_targets(np.array([3.0, 1.0, 2.0]), (0.0, 1.0, 2.0))
    assert (v >= 0).all() and v[1] < v[2] < v[0]


def test_date_quantiles_from_horizon_curve():
    from takfi.evaluation.p2_eval import curve_quantile
    K = np.array([[0, 6, 12, 24, 30.0], [0, 6, 12, 24, 30.0], [0, 6, 12, 24, 30.0]])
    V = np.array([[0, 0.2, 0.6, 0.9, 0.9], [0, 0.1, 0.2, 0.3, 0.3], [0, 0.5, 0.5, 0.5, 0.5]])
    assert np.allclose(curve_quantile(K, V, 0.5), [6 + 0.75 * 6, 30.0, 6.0])  # never reaches 0.5 -> time left
    assert np.allclose(curve_quantile(K, V, 0.1), [3.0, 6.0, 1.2])
    lo, mid, hi = (curve_quantile(K, V, q) for q in (0.1, 0.5, 0.9))
    assert (lo <= mid).all() and (mid <= hi).all()


def test_truth_keeps_exhausting_cases_predicted_as_none():
    from takfi.evaluation.p2_eval import date_fns
    cfg = {"horizons_h": [6], "quantiles": [0.1, 0.5, 0.9]}
    d = pd.DataFrame({"hours_left": [48.0, 48.0], "T_obs": [10.0, np.nan], "m_p": [0.05, 0.05],
                      "m_h10": [np.inf] * 2, "m_h50": [np.inf] * 2, "m_h90": [np.inf] * 2,
                      "m_F_6h": [0.0, 0.0], "m_F_renewal": [0.05, 0.05], "y_6h": [0.0, 0.0], "y_renewal": [1.0, 0.0]})
    f = date_fns(d, "m", None, 0.2, cfg)
    w = np.ones(2)
    assert f["date_mae_h_exhausting"](w) == 38.0           # says "no exhaustion": error = time left - T
    assert f["says_no_exhaustion_when_exhausting"](w) == 1.0
    assert f["coverage_raw_exhausting"](w) == 0.0
