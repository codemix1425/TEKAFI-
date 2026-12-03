"""No customer in two groups; test is the last cycle of unseen customers only."""
import pandas as pd

from takfi.evaluation.splits import SHARES, TEST_CYCLE, assign_groups, split


def _subs(n=2000, plans=20):
    return pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(n)],
                         "plan_id": [f"p{i % plans}" for i in range(n)]})


def test_every_customer_in_exactly_one_group_with_the_planned_shares():
    g = assign_groups(_subs())
    assert g.index.is_unique and len(g) == 2000
    share = g.value_counts(normalize=True)
    for name, target in SHARES.items():
        assert abs(share[name] - target) < 0.02


def test_groups_are_stable_and_do_not_depend_on_row_order():
    s = _subs()
    a = assign_groups(s)
    b = assign_groups(s.sample(frac=1, random_state=1))
    assert a.sort_index().equals(b.sort_index())
    # adding customers does not move existing ones within the same plan more than a few
    bigger = assign_groups(_subs(2400))
    assert (bigger.loc[a.index] == a).mean() > 0.8


def test_each_plan_reaches_every_group():
    s = _subs()
    g = assign_groups(s)
    per_plan = s.assign(group=s.customer_id.map(g)).groupby("plan_id").group.nunique()
    assert (per_plan == len(SHARES)).all()


def _cycles(s):
    """30-day cycles, customers starting on different days (like the generator's jitter)."""
    rows = []
    for i, c in enumerate(s.customer_id):
        start = pd.Timestamp("2027-01-01") + pd.Timedelta(days=i % 28)
        for k in (1, 2, 3):
            rows.append((c, k, start + pd.Timedelta(days=30 * (k - 1)), start + pd.Timedelta(days=30 * k)))
    return pd.DataFrame(rows, columns=["customer_id", "cycle_index", "cycle_start", "renewal_date"])


def test_split_has_no_customer_or_time_overlap():
    s = _subs(400)
    g = assign_groups(s)
    cyc = _cycles(s)
    snaps = cyc.assign(t=cyc.cycle_start + pd.Timedelta(days=1))[["customer_id", "cycle_index", "t"]]
    parts = split(snaps, g, cyc)
    ids = [set(p.customer_id) for p in parts.values()]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert not ids[i] & ids[j]
    assert set(parts["test"].cycle_index) == {TEST_CYCLE}
    assert TEST_CYCLE not in set(pd.concat([parts[n] for n in ("train", "validation", "calibration")]).cycle_index)


def test_fit_data_ends_before_the_test_period_starts_in_calendar_time():
    s = _subs(400)
    g = assign_groups(s)
    cyc = _cycles(s)
    snaps = pd.concat([cyc.assign(t=cyc.cycle_start + pd.Timedelta(days=d))[["customer_id", "cycle_index", "t"]]
                       for d in range(30)], ignore_index=True)
    parts = split(snaps, g, cyc)
    fit = pd.concat([parts[n] for n in ("train", "validation", "calibration")])
    assert fit.t.max() < parts["test"].t.min()
    assert len(parts["train"]) > 0
