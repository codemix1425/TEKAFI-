// تكفي؟ — front end. Every number comes from the API (live mode) or from JSON files the API wrote in
// advance (static mode, window.TAKFI_STATIC in config.js: no server needed, e.g. a simple website).
// Nothing is computed here except layout and the customer's own alert rules (on the API's risk timeline).
const $ = (id) => document.getElementById(id);
const STATIC = window.TAKFI_STATIC === true;
const API_BASE = (window.TAKFI_API_BASE || "").replace(/\/$/, "");
const atKey = (at) => at.replace(/:/g, "-");

function staticPath(path) {
  const [p, qs] = path.split("?");
  const q = new URLSearchParams(qs || "");
  const at = q.get("at");
  const fixed = { "/health": "health", "/customers": "customers", "/alert-presets": "alert-presets",
    "/operator/overview": "operator/overview", "/operator/risk-list": "operator/risk-list", "/operator/performance": "operator/performance" };
  if (fixed[p]) return `data/${fixed[p]}.json`;
  if (p === "/postpaid/customers") return "data/postpaid/customers.json";
  if (p === "/postpaid/operator") return "data/postpaid/operator.json";
  const pp = p.match(/^\/postpaid\/customers\/([^/]+)$/);
  if (pp) return `data/postpaid/c/${pp[1]}.json`;
  if (p === "/business/impact") return `data/business/impact-${q.get("scenario") || "medium"}.json`;
  const m = p.match(/^\/customers\/([^/]+)\/([a-z-]+)$/);
  if (m) return (["addons", "risk-timeline", "meta"].includes(m[2]) || !at) ? `data/c/${m[1]}/${m[2]}.json` : `data/c/${m[1]}/${atKey(at)}/${m[2]}.json`;
  throw new Error(`غير موجود في النسخة الثابتة: ${path}`);
}

const api = async (path) => {
  const url = STATIC ? staticPath(path) : API_BASE + path;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};
const fmtDate = (iso) => iso ? new Date(iso + (iso.endsWith("Z") || iso.includes("+") ? "" : "Z"))
  .toLocaleString("ar-SA-u-nu-latn", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", timeZone: "UTC" }) : "—";
const fmtDay = (iso) => new Date(iso + "Z").toLocaleDateString("ar-SA-u-nu-latn", { day: "numeric", month: "short", timeZone: "UTC" });
const gb = (mb) => mb == null ? "غير محدود" : (mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`);
const pct = (x) => x == null ? "—" : `${Math.round(x * 100)}%`;
// a count of days in correct Arabic: يوم · يومين · 3–10 أيام · 11+ يوم (fractions stay "يوم")
const dayN = (n) => n === 1 ? "يوم" : n === 2 ? "يومين" : Number.isInteger(n) && n >= 3 && n <= 10 ? `${n} أيام` : `${n} يوم`;
const OPS = { stc: "stc", mobily: "موبايلي", zain: "زين" };

let state = { cid: null, times: [], at: null, timer: null, timeline: null, presets: null, mode: "pre", view: "customer" };

// ------------------------------------------------------------------ tabs (customer / operator) x section (prepaid / postpaid)
function showView() {
  const id = state.mode === "post" ? `view-post-${state.view}` : `view-${state.view}`;
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("hidden", v.id !== id));
  document.body.classList.toggle("post-mode", state.mode === "post");
  if (state.view === "operator") (state.mode === "post" ? loadPostOperator : loadOperator)();
}
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  state.view = b.dataset.view;
  showView();
});
document.querySelectorAll("#mode button").forEach((b) => b.onclick = () => {
  if (state.mode === b.dataset.mode) return;
  document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("active", x === b));
  state.mode = b.dataset.mode;
  if (state.mode === "post") enterPostpaid(); else leavePostpaid();
  showView();
  if (typeof botReset === "function") botReset();
});

// ------------------------------------------------------------------ customer
async function init() {
  const h = await api("/health");
  $("clock").textContent = `الآن (ساعة العرض): ${fmtDate(h.demo_clock)} · ` +
    (STATIC ? `نسخة عرض: ${h.demo_customers} عملاء مختارين` : `${h.customers.toLocaleString("en")} عميل لم يرهم النموذج`);
  const list = await api("/customers?limit=2000");
  state.names = Object.fromEntries(list.map((c) => [c.customer_id, c.persona || ""]));
  const sel = $("cust");
  list.forEach((c) => {
    const o = document.createElement("option");
    o.value = c.customer_id;
    o.textContent = `${c.persona ? c.persona + " · " : ""}${c.customer_id} · ${OPS[c.operator] || c.operator} · ${c.plan} · خطر ${pct(c.risk)}`;
    sel.appendChild(o);
  });
  sel.onchange = () => pickCustomer(sel.value);
  state.preList = list;
  buildCustMenu(list);
  $("tab-cust").addEventListener("click", (e) => { e.stopPropagation(); custMenu(); });
  document.addEventListener("click", (e) => { if (!$("cust-menu").contains(e.target)) custMenu(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") custMenu(false); });
  state.presets = await api("/alert-presets");
  initPrefs();
  const q = new URLSearchParams(location.search).get("c");
  pickCustomer(q && list.some((c) => c.customer_id === q) ? q : (STATIC ? list[0] : list[Math.floor(list.length * 0.08)]).customer_id);
}

// customer list: a menu under the "العميل" tab in the header (the <select> stays, hidden)
function buildCustMenu(list, pick = pickCustomer, badge = null, title = "اختر العميل (السيناريو)") {
  const lvl = (r) => r >= 0.88 ? "bad" : r >= 0.5 ? "warn" : "ok";
  badge = badge || ((c) => [lvl(c.risk), `خطر ${pct(c.risk)}`]);
  $("cust-menu").innerHTML = `<div class="cm-h">${title}</div>` + list.map((c) => { const [cls, txt] = badge(c);
    return `<button class="cm-i" role="option" data-c="${c.customer_id}"><span><b>${c.persona || c.customer_id}</b>` +
    `<small>${c.story ? c.story + " · " : ""}<bdi>${c.customer_id}</bdi> · ${OPS[c.operator] || c.operator} · <bdi>${c.plan}</bdi></small></span>` +
    `<em class="${cls}">${txt}</em></button>`; }).join("");
  document.querySelectorAll("#cust-menu .cm-i").forEach((b) => b.onclick = (e) => {
    e.stopPropagation(); custMenu(false); pick(b.dataset.c);
  });
}
function custMenu(open = $("cust-menu").classList.contains("hidden")) {
  $("cust-menu").classList.toggle("hidden", !open);
  $("tab-cust").classList.toggle("open", open);
}

async function pickCustomer(cid) {
  const name = state.names && state.names[cid];
  $("cust-cur").textContent = ` · ${name || cid}`;
  $("hello").innerHTML = `هلا <span>${name || cid}</span> 👋`;
  document.querySelectorAll("#cust-menu .cm-i").forEach((b) => b.classList.toggle("active", b.dataset.c === cid));
  state.cid = cid;
  state.timeline = null;
  state.d = null;
  if (typeof botReset === "function") botReset();
  $("cust").value = cid;
  let def;
  if (STATIC) {  // only the exported times exist
    const meta = await api(`/customers/${cid}/meta`);
    state.times = meta.times;
    def = meta.default;
  } else {
    const tl = (await api(`/customers/${cid}/status`)).timeline;
    const t0 = new Date(tl.first + "Z").getTime(), t1 = new Date(tl.last + "Z").getTime();
    state.times = [];
    for (let t = t0; t <= t1; t += 6 * 3600e3) state.times.push(new Date(t).toISOString().slice(0, 19));
    def = tl.default;
  }
  const slider = $("at");
  slider.max = state.times.length - 1;
  slider.value = Math.max(state.times.indexOf(def), 0);
  $("wi-red").step = STATIC ? 10 : 5;
  slider.oninput = () => { $("at-label").textContent = fmtDate(state.times[slider.value]); clearTimeout(state.timer); state.timer = setTimeout(() => refresh(), 250); };
  $("at-label").textContent = fmtDate(state.times[slider.value]);
  const addons = await api(`/customers/${cid}/addons`);
  $("wi-addon").innerHTML = `<option value="">بدون</option>` + addons.map((a) =>
    `<option value="${a.id}">${a.name} · ${a.general_gb == null ? "∞" : a.general_gb} GB · ${dayN(a.validity_days)} · ${a.price_sar} ريال</option>`).join("");
  refresh();
}

async function refresh() {
  const cid = state.cid, at = state.times[$("at").value];
  const q = `?at=${encodeURIComponent(at)}`;
  document.querySelector("main").classList.add("loading");
  const [st, fc, ex, hist, dna] = await Promise.all([
    api(`/customers/${cid}/status${q}`), api(`/customers/${cid}/forecast${q}`), api(`/customers/${cid}/explain${q}`),
    api(`/customers/${cid}/history${q}`), api(`/customers/${cid}/dna${q}`)]);
  if (state.cid !== cid || state.times[$("at").value] !== at) return;
  renderHero(st, fc); renderBalance(st); renderWhy(ex); renderChart(hist, fc, st); renderDna(dna);
  document.querySelector("main").classList.remove("loading");
  $("rec").innerHTML = "<span class='hint'>نحسب أرخص حل بالمحرك…</span>";
  $("plans").innerHTML = "<span class='hint'>نقارن باقات مشغّلك على استهلاكك…</span>";
  // the assistant (bot.js) reads the same answers: state.d now, state.ready once rec and plans arrive
  const d = { cid, at, st, fc, ex, rec: null, plans: null };
  state.d = d;
  const both = Promise.all([api(`/customers/${cid}/recommendations${q}`), api(`/customers/${cid}/plans${q}`)]);
  state.ready = both.then(([rec, plans]) => { d.rec = rec; d.plans = plans; return d; });
  const [rec, plans] = await both;
  if (state.cid === cid && state.times[$("at").value] === at) { renderRec(rec); renderPlans(plans); whatif(); }
  if (!state.timeline) {
    $("al-out").innerHTML = "<span class='hint'>نجهّز سجل الخطر للدورة…</span>";
    const tl = await api(`/customers/${cid}/risk-timeline`);
    if (state.cid !== cid) return;
    state.timeline = tl.points;
  }
  renderAlerts();
}

// ------------------------------------------------------------------ plan that fits the customer
// the customer page speaks to the customer: the custom size is an estimate, not a plan on sale
const CUSTOM_NOTE = "سعر تقديري من أسعار باقات مشغّلك، والباقة مو متوفرة حاليًا";
function renderPlans(r) {
  if (!r.available) { $("plans").innerHTML = `<div class="hint">${r.reason}</div>`; return; }
  const n = r.need_per_30_days_gb;
  const box = (title, name, monthly, sub, cls = "") => `<div class="plan-box ${cls}"><b class="t">${title}</b>${name}` +
    `<div class="p">${monthly} <small>ريال/شهر</small></div><small>${sub}</small></div>`;
  const lasts = (x) => `تكفيك بدون إضافات في ${pct(x.p_no_addon)} من الشهور`;
  const upfront = (x) => x.cycle_days > 31 ? ` · تدفع ${x.price_sar} ريال مقدمًا لـ${dayN(x.cycle_days)}` : "";
  const cur = r.current_expected, best = r.best_existing, c = r.custom;
  let h = `<div class="rec-main">${r.text}</div>` +
    `<div class="hint">احتياجك في الشهر: عام ${n.general.p50} GB (وقد يصل ${n.general.p80})، سوشيال ${n.social.p50} GB (وقد يصل ${n.social.p80}) · من ${r.observed_days === 1 ? "يوم كامل" : r.observed_days === 2 ? "يومين كاملين" : r.observed_days <= 10 ? r.observed_days + " أيام كاملة" : r.observed_days + " يوم كامل"}</div>` +
    `<div class="plan-cmp">`;
  if (cur) h += box("باقتك الحالية", cur.name, cur.expected_monthly_sar, `مع الإضافات اللي بتحتاجها · ${lasts(cur)}` +
    (r.actual_spend_per_cycle_sar ? ` · صرفك الفعلي ${r.actual_spend_per_cycle_sar} ريال/دورة` : ""));
  if (r.verdict === "switch") h += box("الأوفر لك من باقات مشغّلك", best.name, best.expected_monthly_sar, lasts(best) + upfront(best), "best");
  else if (r.comfortable_existing && !r.comfortable_existing.is_current) h += box("خيار أريح", r.comfortable_existing.name, r.comfortable_existing.expected_monthly_sar, lasts(r.comfortable_existing) + upfront(r.comfortable_existing));
  h += box("باقة على مقاسك", `${c.general_gb} GB عام${c.social_gb ? ` + ${c.social_gb} GB سوشيال` : ""} · 30 يوم`,
    c.expected_monthly_sar, `${lasts(c)} · ${CUSTOM_NOTE}`, "custom");
  h += `</div><div class="hint">${r.caveat}</div>`;
  $("plans").innerHTML = h;
}

// ------------------------------------------------------------------ alerts the customer configures
const PREFS_KEY = "takfi-alert-prefs";
let prefs = Object.assign({ sens: "balanced", days: 2, bal: 0, rep: "daily" }, JSON.parse(localStorage.getItem(PREFS_KEY) || "{}"));

function initPrefs() {
  const p = state.presets;
  $("al-sens").innerHTML = p.sensitivity.map((s) => `<button data-k="${s.key}"><b>${s.name}</b>` +
    `<small>يمسك ${pct(s.caught_24h_before)} قبل يوم · خاطئة ${pct(s.false_alerts)}</small></button>`).join("");
  // where these figures come from (Test customers, post-hoc evaluation of version E): always shown with them
  $("al-note").textContent = p.note || "";
  $("al-days").innerHTML = p.days_before.map((d) => `<option value="${d}">${d ? dayN(d) : "لا"}</option>`).join("");
  $("al-bal").innerHTML = p.balance_left.map((b) => `<option value="${b}">${b ? b + "%" : "لا"}</option>`).join("");
  $("al-rep").innerHTML = p.repeat.map((r) => `<option value="${r.key}">${r.name}</option>`).join("");
  const sync = () => {
    document.querySelectorAll("#al-sens button").forEach((b) => b.classList.toggle("active", b.dataset.k === prefs.sens));
    $("al-days").value = prefs.days; $("al-bal").value = prefs.bal; $("al-rep").value = prefs.rep;
  };
  const save = () => { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); sync(); renderAlerts(); };
  document.querySelectorAll("#al-sens button").forEach((b) => b.onclick = () => { prefs.sens = b.dataset.k; save(); });
  $("al-days").onchange = () => { prefs.days = +$("al-days").value; save(); };
  $("al-bal").onchange = () => { prefs.bal = +$("al-bal").value; save(); };
  $("al-rep").onchange = () => { prefs.rep = $("al-rep").value; save(); };
  sync();
}

const ms = (iso) => Date.parse(iso + "Z");

function computeAlerts(points, at) {
  const th = state.presets.sensitivity.find((s) => s.key === prefs.sens).threshold;
  const every = { once: Infinity, "12h": 12, daily: 24 }[prefs.rep];
  const out = [];
  let active = false, last = null;
  for (const p of points) {
    if (p.t > at) break;
    const why = [];
    if (p.risk >= th) why.push(`احتمال نفاد باقتك قبل التجديد ${pct(p.risk)}`);
    if (prefs.days > 0 && p.likely_runout) {
      const h = (ms(p.likely_runout) - ms(p.t)) / 36e5;
      if (h <= prefs.days * 24) why.push(`غالبًا تنفد خلال ${h < 24 ? Math.max(Math.round(h), 1) + " ساعة" : dayN(Math.round(h / 24))} (${fmtDate(p.likely_runout)})`);
    }
    if (prefs.bal > 0 && p.general_left != null && p.general_left * 100 <= prefs.bal) why.push(`باقي ${pct(p.general_left)} من إنترنتك العام`);
    if (!why.length) { active = false; continue; }
    if (!active || (ms(p.t) - last) / 36e5 >= every) { out.push({ t: p.t, why }); last = ms(p.t); }
    active = true;
  }
  return { alerts: out, active, next: active && isFinite(every) ? new Date(last + every * 36e5).toISOString().slice(0, 19) : null };
}

function renderAlerts() {
  if (!state.timeline || !state.presets) return;
  const at = state.times[$("at").value];
  const r = computeAlerts(state.timeline, at);
  let h = r.alerts.length ? "" : "<div class='hint'>ما وصلك أي تنبيه في هذي الدورة لين الحين بهالإعدادات.</div>";
  h += r.alerts.slice(-4).reverse().map((a) => `<div class="alert"><small>${fmtDate(a.t)}</small>${a.why.join(" · ")}</div>`).join("");
  if (r.alerts.length > 4) h += `<div class="hint">و${r.alerts.length - 4} تنبيهات أقدم</div>`;
  if (r.next) h = `<div class="alert next"><small>التذكير القادم</small>${fmtDate(r.next)}</div>` + h;
  $("al-out").innerHTML = h;
}

// The answer in words. The alert stays the model's decision (the evaluated one); the words never say
// "تكفي" when the general balance is already gone or when the simulation of this customer's own
// usage shows a run-out date (>= 50% of its paths), so the card never contradicts the date beside it.
function answerOf(st, fc) {
  const p = st.risk.probability, q = fc && fc.available ? fc.p_run_out : 0;
  if (st.balance.general_mb != null && st.balance.general_mb <= 0) return ["bad", "لا، ما تكفي"];
  if (st.risk.alert) return ["bad", "لا، غالبًا ما تكفي"];
  if (p >= 0.5 || q >= 0.5) return ["warn", "يمكن ما تكفي"];
  return ["ok", "نعم، تكفي غالبًا"];
}

// 0.879 under a 0.88 threshold must not read "88%" next to "التنبيه عند 88%": one decimal when rounding would cross it
function riskPct(r) {
  const p = r.probability, t = r.alert_threshold;
  return (p < t) === (Math.round(p * 100) < Math.round(t * 100)) ? pct(p) : `${(Math.floor(p * 1000) / 10).toFixed(1)}%`;
}

function renderHero(st, fc) {
  const p = st.risk.probability;
  const hero = $("hero"), [cls, words] = answerOf(st, fc);
  hero.className = "hero card " + cls;
  $("answer").textContent = words;
  $("answer-sub").textContent = `${st.plan.name} · ${OPS[st.operator]} · الدورة ${st.cycle.index}` +
    (st.risk.alert ? " · تنبيه مبكر" : "");
  $("k-risk").textContent = riskPct(st.risk);
  $("k-risk-note").textContent = `التنبيه عند ${pct(st.risk.alert_threshold)} فأكثر`;
  if (fc.available && fc.run_out_date) {
    $("k-date").textContent = fmtDate(fc.run_out_date.likely);
    $("k-date-note").textContent = `بين ${fmtDate(fc.run_out_date.early)} و${fc.run_out_date.late ? fmtDate(fc.run_out_date.late) : "التجديد"}` +
      ` · المحاكاة: ${pct(fc.p_run_out)}`;
  } else {
    $("k-date").textContent = fc.available ? "غالبًا ما ينفد" : "—";
    $("k-date-note").textContent = fc.available ? `احتمال النفاد بالمحاكاة ${pct(fc.p_run_out)}` : fc.reason;
  }
  $("k-days").textContent = `${st.cycle.days_left.toFixed(1)} يوم`;
  $("k-renew").textContent = `التجديد ${fmtDate(st.cycle.renewal)}`;
  $("k-need").textContent = fc.available ? (fc.shortage_mb.p50 > 0 ? gb(fc.shortage_mb.p50) : "لا شيء") : "—";
  if (fc.available) $("k-need").nextElementSibling.textContent = `من ${gb(fc.shortage_mb.p10)} إلى ${gb(fc.shortage_mb.p90)}`;
}

function bar(label, left, total, cls = "") {
  if (left == null) return `<div class="row"><span>${label}</span><b>غير محدود</b></div>`;
  const share = total ? Math.max(0, Math.min(1, left / total)) : 0;
  return `<div class="row"><span>${label}</span><b>${gb(left)} من ${gb(total)}</b></div><div class="bar ${cls}"><i style="width:${share * 100}%"></i></div>`;
}

function renderBalance(st) {
  const b = st.balance;
  $("balance").innerHTML = bar("الإنترنت العام", b.general_mb, b.general_granted_mb) +
    (b.social_unlimited ? `<div class="row"><span>السوشيال</span><b>غير محدود</b></div>` : bar("السوشيال", b.social_mb, b.social_granted_mb, "s")) +
    `<div class="hint">${st.plan.social_fallback_to_general ? "إذا خلص السوشيال يُخصم من العام." : "السوشيال لا ينتقل للعام."}` +
    (b.hours_since_latest_record > 12 ? ` آخر سجل وصل قبل ${Math.round(b.hours_since_latest_record)} ساعة.` : "") + `</div>`;
}

function renderRec(rec) {
  const b = rec.daily_budget_without_buying;
  $("budget").innerHTML = `<div class="row"><span>عام</span><b>${gb(b.general_mb_per_day)} / يوم</b></div>` +
    `<div class="row"><span>سوشيال</span><b>${b.social_mb_per_day == null ? "غير محدود" : gb(b.social_mb_per_day) + " / يوم"}</b></div>` +
    `<div class="hint">${b.note} · باقي ${dayN(b.days_left)}</div>`;
  if (!rec.available) { $("rec").innerHTML = `<div class="hint">${rec.reason}</div>`; return; }
  const opt = (o, best) => `<div class="opt ${best ? "best" : ""}">${best ? `<small class="tag">الأفضل لك</small>` : ""}<span>${o.addons.length ? o.addons.map((a) => a.name).join(" + ") : "بدون شراء"}</span>` +
    `<span>${o.cost_sar ? o.cost_sar + " ريال · " : ""}يكفي في ${pct(o.p_lasts)}</span></div>`;
  let h = `<div class="rec-main">${rec.text}</div>`;
  h += opt(rec.recommended, true);
  rec.alternatives.forEach((a) => h += opt(a, false));
  if (rec.action === "buy") h += opt(rec.no_purchase, false).replace("بدون شراء", "لو ما اشتريت شيء");
  if (!rec.reached_safety) h += `<div class="note">ما فيه خيار يوصل ${pct(rec.safety)}: هذا الأقرب (أقل عجز متوقع).</div>`;
  $("rec").innerHTML = h;
}

function renderWhy(ex) {
  const all = [...ex.raises_risk.map((r) => ({ ...r, up: true })), ...ex.lowers_risk.map((r) => ({ ...r, up: false }))];
  const mx = Math.max(...all.map((r) => Math.abs(r.push)), 0.01);
  $("why").innerHTML = (ex.raises_risk.length ? "<div class='hint'>يرفع الخطر</div>" : "") +
    ex.raises_risk.map((r) => `<div class="reason"><span>${r.text}</span><div class="rb up" style="width:${Math.abs(r.push) / mx * 100}%"></div></div>`).join("") +
    (ex.lowers_risk.length ? "<div class='hint'>يخفّض الخطر</div>" : "") +
    ex.lowers_risk.map((r) => `<div class="reason"><span>${r.text}</span><div class="rb down" style="width:${Math.abs(r.push) / mx * 100}%"></div></div>`).join("");
}

function renderChart(hist, fc, st, target = "chart") {
  const days = hist.days.slice(-21);
  const fan = fc.available ? fc.daily_fan_mb : [];
  const n = days.length + fan.length;
  const W = 1000, H = 260, pad = 34, bw = (W - 2 * pad) / Math.max(n, 1);
  const max = Math.max(1, ...days.map((d) => d.general_mb + d.social_mb), ...fan.map((f) => f.p90)) * 1.08;
  const y = (v) => H - pad - (v / max) * (H - 2 * pad);
  let s = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  for (let i = 0; i <= 4; i++) {
    const v = max * i / 4;
    s += `<line x1="${pad}" x2="${W - pad}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${W - 4}" y="${y(v) + 4}" font-size="11" fill="var(--muted)" text-anchor="end">${gb(v)}</text>`;
  }
  // x runs right-to-left (RTL): oldest on the right
  const x = (i) => W - pad - (i + 1) * bw;
  days.forEach((d, i) => {
    const hg = (d.general_mb / max) * (H - 2 * pad), hs = (d.social_mb / max) * (H - 2 * pad);
    s += `<rect x="${x(i) + 2}" width="${bw - 4}" y="${y(d.general_mb)}" height="${hg}" fill="var(--g)" opacity="${d.complete ? 1 : .45}"><title>${fmtDay(d.day)}: عام ${gb(d.general_mb)}</title></rect>`;
    s += `<rect x="${x(i) + 2}" width="${bw - 4}" y="${y(d.general_mb + d.social_mb)}" height="${hs}" fill="var(--s)" opacity="${d.complete ? 1 : .45}"><title>سوشيال ${gb(d.social_mb)}</title></rect>`;
    if (i % 3 === 0) s += `<text x="${x(i) + bw / 2}" y="${H - 12}" font-size="11" fill="var(--muted)" text-anchor="middle">${fmtDay(d.day)}</text>`;
  });
  const lastDay = days.length ? new Date(days[days.length - 1].day + "Z") : null;
  hist.purchases.forEach((p) => {
    const i = days.findIndex((d) => d.day.slice(0, 10) === p.at.slice(0, 10));
    if (i >= 0) s += `<circle cx="${x(i) + bw / 2}" cy="${pad - 8}" r="6" fill="var(--ok)"><title>شراء ${p.name} (${p.price_sar} ريال)</title></circle>`;
  });
  const xn = (i) => x(days.length + i);
  s += `<line x1="${x(days.length - 1)}" x2="${x(days.length - 1)}" y1="${pad - 16}" y2="${H - pad}" stroke="var(--ink)" stroke-dasharray="4 4"/><text x="${x(days.length - 1) - 4}" y="${pad - 18}" font-size="11" fill="var(--ink)" text-anchor="end">الآن</text>`;
  fan.forEach((f, i) => {
    s += `<rect x="${xn(i) + 2}" width="${bw - 4}" y="${y(f.p90)}" height="${Math.max(y(f.p10) - y(f.p90), 1)}" fill="var(--f)" opacity=".28"><title>اليوم ${f.day}: ${gb(f.p10)}–${gb(f.p90)}</title></rect>`;
    s += `<line x1="${xn(i) + 2}" x2="${xn(i) + bw - 2}" y1="${y(f.p50)}" y2="${y(f.p50)}" stroke="var(--f)" stroke-width="3"/>`;
    if (lastDay && i % 3 === 0) { const d = new Date(lastDay.getTime() + (i + 1) * 864e5); s += `<text x="${xn(i) + bw / 2}" y="${H - 12}" font-size="11" fill="var(--muted)" text-anchor="middle">${fmtDay(d.toISOString().slice(0, 19))}</text>`; }
  });
  s += `</svg>`;
  $(target).innerHTML = s;
}

function renderDna(d) {
  if (!d.available) { $("dna").innerHTML = "<div class='hint'>البيانات قليلة لبناء البصمة.</div>"; return; }
  const slots = Object.entries(d.slot_share), wk = Object.entries(d.weekday_mb);
  const mx = Math.max(...wk.map((w) => w[1]), 1);
  $("dna").innerHTML =
    `<div class="kpi"><span>مستواك</span><b>${gb(d.level_mb_per_day)} / يوم</b><small>الوسيط</small></div>` +
    `<div class="kpi"><span>انتظامك</span><b>${d.regularity}</b><small>معامل التذبذب ${d.daily_cv}</small></div>` +
    `<div class="kpi"><span>وقت الذروة</span><b>${d.peak_slot}</b><small>${slots.map(([k, v]) => `${k}: ${pct(v)}`).join(" · ")}</small></div>` +
    `<div class="kpi"><span>أعلى يوم: ${d.peak_day} · سوشيال ${pct(d.social_share)}</span>` +
    `<div class="mini">${wk.map(([, v]) => `<i style="height:${v / mx * 100}%"></i>`).join("")}</div>` +
    `<div class="mini-l">${wk.map(([k]) => `<span>${k.slice(0, 3)}</span>`).join("")}</div></div>`;
}

async function whatif() {
  const v = +$("wi-red").value;
  $("wi-red-l").textContent = v === 0 ? "بدون تغيير" : v > 0 ? `أقل بـ${v}%` : `أكثر بـ${-v}%`;
  const at = state.times[$("at").value];
  let r;
  if (STATIC) {  // a grid computed in advance: usage change alone, or one add-on alone
    const grid = await api(`/customers/${state.cid}/whatif?at=${encodeURIComponent(at)}`);
    const addon = $("wi-addon").value;
    if (addon && v !== 0) { $("wi-out").innerHTML = "<span class='hint'>في نسخة العرض: جرّب الشراء أو تغيير الاستهلاك، كل واحد لحاله.</span>"; return; }
    r = grid[`${addon}|${v}`];
    if (!r) { $("wi-out").textContent = "غير متاح في نسخة العرض."; return; }
  } else {
    const params = new URLSearchParams({ at, addons: $("wi-addon").value, reduce: Math.max(v, 0) / 100, increase: Math.max(-v, 0) / 100 });
    r = await api(`/customers/${state.cid}/whatif?${params}`);
  }
  if (!r.available && r.available !== undefined) { $("wi-out").textContent = "سجل الاستهلاك قصير."; return; }
  $("wi-out").innerHTML = `تكفي حتى التجديد في <b>${pct(r.p_lasts)}</b> من السيناريوهات<br>` +
    // the date is the plan's balance running out; with a purchase the question is whether the shortfall is covered,
    // so a date is only shown when most paths still fall short
    (r.likely_run_out && r.p_lasts < 0.5 ? `ينفد غالبًا: <b>${fmtDate(r.likely_run_out)}</b><br>` : "غالبًا ما ينفد قبل التجديد<br>") +
    `العجز المتوقع: <b>${gb(r.expected_shortage_mb)}</b>` + (r.cost_sar ? ` · التكلفة ${r.cost_sar} ريال` : "");
}
let wiTimer;
$("wi-red").oninput = () => { clearTimeout(wiTimer); wiTimer = setTimeout(whatif, 200); };
$("wi-addon").onchange = whatif;

// ------------------------------------------------------------------ operator
let opLoaded = false;
async function loadOperator() {
  if (opLoaded) return;
  opLoaded = true;
  const [ov, list] = await Promise.all([api("/operator/overview"), api("/operator/risk-list?limit=40")]);
  const mx = Math.max(...ov.risk_bins.map((b) => b.customers), 1);
  const zone = (b) => b.from >= ov.alert_threshold ? ["var(--bad)", "يوصله تنبيه"] : b.from >= 0.5 ? ["var(--warn)", "تحت المراقبة"] : ["var(--g)", "آمن غالبًا"];
  $("op-bins").innerHTML =
    `<div class="hint" style="margin:0 0 8px">كل عميل له احتمال أن تنفد باقته قبل التجديد. هنا نجمع العملاء حسب هذا الاحتمال: كل شريط = عدد العملاء في هذا المدى.</div>` +
    ov.risk_bins.map((b) => { const [c, l] = zone(b);
      return `<div class="row"><span>من ${pct(b.from)} إلى ${pct(b.to)} <small style="color:${c}">· ${l}</small></span><b>${b.customers.toLocaleString("en")} عميل</b></div><div class="bar"><i style="width:${b.customers / mx * 100}%;background:${c}"></i></div>`; }).join("");
  $("op-sum").innerHTML = `من أصل <b>${ov.customers.toLocaleString("en")}</b> عميل، <b>${ov.alerts.toLocaleString("en")}</b> فقط يوصلهم تنبيه الآن (احتمالهم ${pct(ov.alert_threshold)} أو أكثر). ` +
    `الأغلبية آمنة فما نزعجهم، والتركيز على القلة المعرّضة فعلًا للنفاد.`;
  const head = `<div class="item hint"><span>العميل · المشغّل · الباقة</span><b>خطر النفاد · باقي على التجديد</b></div>`;
  const note = STATIC ? `<div class="hint">في النسخة التجريبية يظهر عملاء العرض الستة فقط، مرتبين من الأعلى خطرًا. اضغط على أي عميل لتفتح صفحته.</div>` : "";
  $("op-list").innerHTML = head + list.map((c) => `<div class="item" data-c="${c.customer_id}"><span>${c.persona ? `<b>${c.persona}</b> · ` : ""}<bdi>${c.customer_id}</bdi> · ${OPS[c.operator]} · <bdi>${c.plan}</bdi></span><b>${pct(c.risk)} · باقي ${dayN(c.days_left)}</b></div>`).join("") + note;
  document.querySelectorAll("#op-list .item[data-c]").forEach((el) => el.onclick = () => {
    document.querySelector('.tab[data-view="customer"]').click(); pickCustomer(el.dataset.c);
  });
}

const METHOD = { model: "النموذج", moving_average_3d: "المتوسط المتحرك 3 أيام", alert_80: "قاعدة 80%" };
function renderPerf(p) {
  const rows = p.rows.filter((r) => r.match === "false_alert_rate" && r.threshold != null);
  const ci = (r, k) => r[`ci_${k}`] ? ` <small>(${pct(r[`ci_${k}`][0])}–${pct(r[`ci_${k}`][1])})</small>` : "";
  $("op-perf").innerHTML = `<table><thead><tr><th>الطريقة</th><th>الشرط (على Validation)</th><th>تنبيهات خاطئة</th><th>تنبيه قبل 24 ساعة</th><th>وسيط المهلة</th></tr></thead><tbody>` +
    rows.map((r) => `<tr class="${r.method === p.product_method ? "hl" : ""}"><td>${r.label || METHOD[r.method]}</td><td>خاطئة ≤ ${pct(r.target)}</td>` +
      `<td>${pct(r.false_alert_rate)}${ci(r, "false_alert_rate")}</td><td>${pct(r.recall_24h)}${ci(r, "recall_24h")}</td><td>${Math.round(r.median_lead_hours)} ساعة</td></tr>`).join("") +
    `</tbody></table><div class="note">${p.note}</div>`;
}

async function loadImpact(s) {
  const r = await api(`/business/impact?scenario=${s}`);
  const y = r.yearly, e = r.measured_effects_per_cycle, a = r.assumptions;
  const sar = (v) => `${(v / 1e6).toFixed(1)} مليون ريال`;
  $("op-impact").innerHTML =
    `<div class="kpis"><div class="kpi"><span>صافي الأثر السنوي</span><b class="big">${sar(y.net_sar)}</b><small>لكل ${(r.subscribers / 1e6).toFixed(0)} مليون مشترك</small></div>` +
    `<div class="kpi"><span>دورات عجز تم تجنبها</span><b>${(y.shortages_avoided / 1e3).toFixed(0)} ألف</b><small>${pct(e.baseline_covered_all)} → ${pct(e.policy_covered_all)} بدون عجز</small></div>` +
    `<div class="kpi"><span>اتصالات دعم أقل</span><b>${(y.support_contacts_avoided / 1e3).toFixed(1)} ألف</b><small>${sar(y.support_savings_sar)}</small></div>` +
    `<div class="kpi"><span>هامش إضافات إضافي</span><b>${sar(y.extra_addon_margin_sar)}</b><small>شراء غير لازم: ${(y.unneeded_purchases / 1e3).toFixed(0)} ألف (${sar(y.goodwill_cost_sar)})</small></div></div>` +
    `<table style="margin-top:12px"><thead><tr><th>الافتراض</th><th>القيمة</th><th>الصافي لو كان متحفظًا</th><th>الصافي لو كان متفائلًا</th></tr></thead><tbody>` +
    r.sensitivity.map((x) => `<tr><td>${{ follow_rate: "نسبة اتباع التوصية", p_contact_when_short: "احتمال الاتصال بالدعم عند العجز", contact_cost_sar: "تكلفة الاتصال (ريال)", addon_margin: "هامش ربح الإضافات", goodwill_cost_per_unneeded_sar: "تكلفة الشراء غير اللازم" }[x.assumption]}</td>` +
      `<td class="num">${a[x.assumption]}</td><td class="num">${sar(x.net_conservative)}</td><td class="num">${sar(x.net_optimistic)}</td></tr>`).join("") +
    `</tbody></table><div class="note">${r.note} أغلب الصافي من إيراد الإضافات؛ وفورات الدعم صغيرة. الآثار المقاسة من تقييم التوصية (${e.rows} لقطة، ${e.customers} عميل، Validation).</div>`;
}

init().catch((e) => { document.querySelector("main").innerHTML = `<div class="card">تعذّر الاتصال بالـAPI: ${e.message}</div>`; });
