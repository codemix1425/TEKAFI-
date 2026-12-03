"""Internal inspection page for generated data (shows simulation truth: team use only).

    uv run streamlit run streamlit_app/app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from takfi.generator.run import OUTPUT_DIR
from takfi.validation.report import load_run

st.set_page_config(page_title="تكفي؟ فحص البيانات", layout="wide")
st.title("فحص البيانات المولّدة")
st.caption("صفحة داخلية: تعرض الحقيقة المرجعية اللي النموذج ما يشوفها.")

runs = sorted(p.name for p in OUTPUT_DIR.iterdir() if (p / "manifest.json").exists()) if OUTPUT_DIR.exists() else []
if not runs:
    st.error("ما فيه بيانات. شغّل: uv run python -m takfi.generator.run")
    st.stop()
run = st.sidebar.selectbox("التشغيل", runs, index=runs.index("default") if "default" in runs else 0)


@st.cache_data
def data(name: str) -> dict:
    return load_run(name)


t = data(run)
prof = t["truth_profiles"].set_index("customer_id")
cyc = t["truth_cycles"]
summary = cyc.groupby("customer_id").agg(deficit_cycles=("had_deficit", "sum"))
scenario = st.sidebar.selectbox("السيناريو", ["الكل", *sorted(prof.scenario.unique())])
ids = [c for c in prof.index if scenario == "الكل" or prof.at[c, "scenario"] == scenario]
cid = st.sidebar.selectbox(
    "العميل", ids,
    format_func=lambda c: f"{c} · {prof.at[c, 'scenario']} · {prof.at[c, 'plan_id']} · عجز {summary.at[c, 'deficit_cycles']}/3")
kind = st.sidebar.radio("نوع البيانات", ["general", "social"], format_func={"general": "عام", "social": "سوشيال"}.get)
grain = st.sidebar.radio("الدقة", ["يومي", "6 ساعات"])

p = t["truth_periods"][t["truth_periods"].customer_id == cid].copy()
u = t["usage_records"][t["usage_records"].customer_id == cid].copy()
ch = t["truth_changes"][t["truth_changes"].customer_id == cid]
c = cyc[cyc.customer_id == cid]
buys = t["addon_purchases"][t["addon_purchases"].customer_id == cid]

lo, hi = p.period_start.min().to_pydatetime(), p.period_end.max().to_pydatetime()
as_of = st.sidebar.slider("وقت التوقع (as of)", min_value=lo, max_value=hi, value=hi, step=pd.Timedelta(hours=6).to_pytimedelta(),
                          format="YYYY-MM-DD HH:mm")
st.sidebar.caption("المرصود = السجلات اللي وصلت قبل هذا الوقت فقط.")

row = prof.loc[cid]
cols = st.columns(6)
cols[0].metric("الشركة", row.operator)
cols[1].metric("الباقة", row.plan_id)
cols[2].metric("السيناريو", row.scenario)
cols[3].metric("CV", row.cv)
cols[4].metric("pace", row.pace)
cols[5].metric("دورات فيها عجز", f"{int(c.had_deficit.sum())}/3")

seen = u[u.record_available_at.notna() & (u.record_available_at <= pd.Timestamp(as_of))]
p["observed_mb"] = p.period_start.map(seen.set_index("period_start")[f"{kind}_used_mb"])
p["observed_balance_mb"] = p.period_start.map(seen.set_index("period_start")[f"{kind}_balance_mb"])
cols_map = {f"{kind}_intent_mb": "الرغبة قبل التقنين", f"{kind}_demand_mb": "الطلب",
            f"{kind}_served_mb": "الاستخدام الفعلي", "observed_mb": "المرصود (as of)"}
if grain == "يومي":
    p["time"] = p.period_start.dt.floor("D")
    series = p.groupby("time")[list(cols_map)].sum(min_count=1)
    bal = p.groupby("time")[[f"{kind}_balance_mb", "observed_balance_mb"]].last()
else:
    p["time"] = p.period_start
    series = p.set_index("time")[list(cols_map)]
    bal = p.set_index("time")[[f"{kind}_balance_mb", "observed_balance_mb"]]

usage = series.rename(columns=cols_map).reset_index().melt("time", var_name="السلسلة", value_name="MB")
bands = ch.assign(end=ch.planned_end_at.fillna(p.period_end.max()))
layers = []
if len(bands):
    layers.append(alt.Chart(bands).mark_rect(opacity=0.12, color="orange").encode(
        x="start_at:T", x2="end:T", tooltip=["scenario", "role", "target", "magnitude", "is_permanent"]))
layers.append(alt.Chart(usage).mark_line(point=grain == "يومي").encode(
    x=alt.X("time:T", title=None), y="MB:Q", color="السلسلة:N", tooltip=["time:T", "السلسلة", "MB"]))
layers.append(alt.Chart(c).mark_rule(strokeDash=[4, 4], color="gray").encode(x="cycle_start:T"))
deficit = c.dropna(subset=["first_deficit_at"])
if len(deficit):
    layers.append(alt.Chart(deficit).mark_rule(color="red", size=2).encode(x="first_deficit_at:T", tooltip=["cycle_index", "deficit_mb"]))
layers.append(alt.Chart(pd.DataFrame({"t": [as_of]})).mark_rule(color="black").encode(x="t:T"))
st.subheader("الاستخدام")
st.caption("برتقالي = تغيّر مزروع · أحمر = أول عجز في الدورة · رمادي = بداية دورة · أسود = وقت التوقع")
st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")

st.subheader("الرصيد")
bal_long = bal.rename(columns={f"{kind}_balance_mb": "الرصيد الحقيقي", "observed_balance_mb": "الرصيد المرصود (as of)"}) \
    .reset_index().melt("time", var_name="السلسلة", value_name="MB")
blayers = [alt.Chart(bal_long).mark_line().encode(x=alt.X("time:T", title=None), y="MB:Q", color="السلسلة:N")]
if len(buys):
    blayers.append(alt.Chart(buys).mark_rule(color="green").encode(x="purchased_at:T", tooltip=["addon_id", "expires_at"]))
st.altair_chart(alt.layer(*blayers).properties(height=220), width="stretch")
if kind == "social" and p.social_balance_mb.isna().all():
    st.info("السوشيال غير محدود في هذي الباقة.")

left, right = st.columns(2)
left.subheader("الدورات (حقيقة)")
left.dataframe(c[["cycle_index", "cycle_start", "renewal_date", "general_demand_mb", "general_served_mb",
                  "social_demand_mb", "social_served_mb", "deficit_mb", "first_deficit_at", "addons_bought"]],
               hide_index=True)
right.subheader("التغيّرات المزروعة (حقيقة)")
right.dataframe(ch[["scenario", "role", "mechanism", "target", "magnitude", "start_at", "planned_end_at", "is_permanent"]],
                hide_index=True)
st.subheader("المشتريات")
st.dataframe(buys, hide_index=True)
with st.expander("ملف العميل كامل"):
    st.json(row.to_dict(), expanded=False)
st.caption(f"سجلات وصلت حتى الآن: {len(seen)} من {len(u)} · مفقودة نهائيًا: {int(u.is_missing.sum())}")
