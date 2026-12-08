// تكفي؟ — postpaid (مفوتر) section. Every number comes from /postpaid/* (live API) or data/postpaid/*.json
// (static export). The page only lays it out, plus the customer's own cap and alert choices.

const SEG_CLS = { committed: "ok", forgetful: "warn", struggling: "bad", evader: "bad" };
const PAY_CLS = { paid: "ok", late: "warn", partial: "bad", unpaid: "bad", not_due: "" };
// chance of going over the plan, in words for the customer (same 50% line as the main card)
// it is about data use only: with unpaid bills, "أمورك طيبة" would read as "all is fine", so the low level says "تكفيك"
const OVER_LEVEL = (p, owed = 0) => p >= 0.5 ? ["bad", "عالي", "غالبًا بتتجاوز باقتك قبل الفاتورة"]
  : p >= 0.15 ? ["warn", "بسيط", "ممكن تتجاوز باقتك لو زاد استهلاكك"]
  : owed > 0 ? ["ok", "تكفيك", "استهلاكك ضمن باقتك (هذا غير المتأخرات)"] : ["ok", "أمورك طيبة", "باقتك تكفيك لين الفاتورة"];
// where the arrears come from: the past bills not paid in full
const owedFrom = (d) => d.payments.bills.filter((x) => x.status === "partial" || x.status === "unpaid")
  .map((x) => `فاتورة ${fmtDay(x.bill_date)}: باقي ${sarP(x.amount - x.paid)}`).join(" + ");
const sarP = (x) => x == null ? "—" : `${Number(x).toFixed(2).replace(/\.00$/, "")} ريال`;
const gbP = (x) => x == null ? "غير محدود" : `${x} GB`;
state.post = null;      // the selected postpaid customer's answer
state.postList = null;

// ------------------------------------------------------------------ section switch
async function enterPostpaid() {
  if (!state.postList) state.postList = await api("/postpaid/customers");
  buildCustMenu(state.postList, pickPost, (c) => [SEG_CLS[segKey(c.segment_ar)] || "ok", c.segment_ar], "اختر عميل مفوتر");
  pickPost(state.postCid || state.postList[0].customer_id);
}
function leavePostpaid() {
  buildCustMenu(state.preList);
  $("cust-cur").textContent = ` · ${(state.names && state.names[state.cid]) || state.cid}`;
  document.querySelectorAll("#cust-menu .cm-i").forEach((b) => b.classList.toggle("active", b.dataset.c === state.cid));
}
const segKey = (ar) => ({ "ملتزم": "committed", "ناسي": "forgetful", "متعسّر": "struggling", "متهرّب": "evader" }[ar]);

async function pickPost(cid) {
  if (state.postCid !== cid) picks = {};  // requests belong to one customer
  state.postCid = cid;
  const c = state.postList.find((x) => x.customer_id === cid);
  $("cust-cur").textContent = ` · ${c ? c.persona : cid}`;
  document.querySelectorAll("#cust-menu .cm-i").forEach((b) => b.classList.toggle("active", b.dataset.c === cid));
  document.querySelector("main").classList.add("loading");
  const d = await api(`/postpaid/customers/${cid}`);
  if (state.postCid !== cid) return;
  state.post = d;
  document.querySelector("main").classList.remove("loading");
  renderPost(d);
  if (typeof botReset === "function" && state.mode === "post") botReset();
}

// ------------------------------------------------------------------ customer page
function renderPost(d) {
  const b = d.bill, owed = d.payments.outstanding_sar;
  $("p-hello").innerHTML = `هلا <span>${d.persona}</span> 👋`;
  $("p-story").textContent = `${d.plan.name} · ${OPS[d.operator]} · مفوتر${d.autopay ? " · الدفع التلقائي مفعّل" : ""} · مشترك من ${dayN(d.tenure_days)}`;
  const hero = $("p-hero");
  if (b.available) {
    const shock = b.p_overage >= 0.5 || (b.vs_usual && b.vs_usual >= 1.2);
    hero.className = "hero card " + (owed > 0 ? "bad" : shock ? "warn" : "ok");
    $("p-answer").textContent = owed > 0 ? `عليك متأخرات ${sarP(owed)}` : shock ? `فاتورتك بتطلع أعلى: ${sarP(b.bill_sar.p50)}` : `فاتورتك على المعتاد: ${sarP(b.bill_sar.p50)}`;
    $("p-sub").textContent = owed > 0
      ? `من فواتير سابقة ما سدّدتها (${owedFrom(d)}) · وفاتورتك الجاية ${fmtDay(b.bill_date)} لحالها متوقعة ${sarP(b.bill_sar.p50)}`
      : `${d.plan.name} (${sarP(d.plan.price_sar)}) · الفاتورة ${fmtDay(b.bill_date)}` + (b.usual_bill_sar ? ` · فاتورتك المعتادة ${sarP(b.usual_bill_sar)}` : "");
    $("pk-bill").textContent = sarP(b.bill_sar.p50);
    $("pk-bill-n").textContent = owed > 0 ? `الشهر الجاي فقط · مع المتأخرات ${sarP(b.bill_sar.p50 + owed)}`
      : b.bill_sar.p10 === b.bill_sar.p90 ? "رسوم الباقة فقط، بدون تجاوز" : `بين ${sarP(b.bill_sar.p10)} و${sarP(b.bill_sar.p90)}`;
    $("pk-exc").textContent = b.already_exceeded ? "تعديتها" : b.exceed_date ? fmtDate(b.exceed_date) : d.plan.general_gb == null ? "باقتك مفتوحة" : "غالبًا ما تتعداها";
    $("pk-exc-n").textContent = d.plan.general_gb == null ? "بيانات غير محدودة" : `باقتك ${d.plan.general_gb} GB · استخدمت ${b.counted_gb} GB`;
    $("pk-days").textContent = dayN(Math.round(b.days_left));
    $("pk-days-n").textContent = `تصدر ${fmtDay(b.bill_date)}`;
    const [lc, lt, ld] = OVER_LEVEL(b.p_overage, owed);
    $("pk-over").innerHTML = `<span class="lvl ${lc}">${lt}</span>`;
    $("pk-over").title = `احتمال ${pct(b.p_overage)} من محاكاة 300 سيناريو`;
    $("pk-over-n").textContent = ld;
  }
  renderUsage(d); renderCap(d); renderFit(d); renderOffers(d); renderPay(d); renderWrap(d); markPicks();
  renderChart(d.chart.history, { available: d.chart.fan.length > 0, daily_fan_mb: d.chart.fan }, null, "p-chart");
  $("p-assume").innerHTML = "<b>مصادر وافتراضات:</b> " + d.assumptions.join(" · ") + ".";
}

function renderUsage(d) {
  const b = d.bill, q = d.plan.general_gb;
  const share = q ? Math.min(b.counted_gb / q, 1) : 0;
  let h = q == null ? `<div class="row"><span>البيانات</span><b>غير محدودة</b></div>`
    : `<div class="row"><span>البيانات العامة</span><b>${b.counted_gb} من ${q} GB</b></div><div class="bar"><i style="width:${share * 100}%;background:${share >= 0.8 ? "var(--warn)" : "var(--g)"}"></i></div>`;
  h += d.plan.social_gb == null ? `<div class="row"><span>السوشيال</span><b>غير محدود</b></div>`
    : d.plan.social_gb === 0 ? `<div class="hint">السوشيال محسوب من البيانات العامة في باقتك.</div>`
    : `<div class="row"><span>السوشيال</span><b>${b.used_gb.social} من ${d.plan.social_gb} GB</b></div><div class="bar s"><i style="width:${Math.min(b.used_gb.social / d.plan.social_gb, 1) * 100}%"></i></div>`;
  $("p-usage").innerHTML = h;
  $("p-why").innerHTML = d.why.map((w) => `<div class="alert">${w}</div>`).join("");
}

// the customer's cap and alerts (saved in the browser)
const PPREF = "takfi-post-prefs";
let pprefs = Object.assign({ cap: 0, a50: false, a80: true, a100: true, before: true }, JSON.parse(localStorage.getItem(PPREF) || "{}"));
delete pprefs.throttle;  // the "no overage, slow internet" option was removed
function pExceedP(b, cap, fee) {  // P(bill > cap): exact from the 300 simulated bills when exported, else from the quantiles
  const k = fee == null ? null : String(Math.round(cap - fee));
  if (b.p_above_cap && k in b.p_above_cap) return b.p_above_cap[k];
  let F = 0;
  b.quantiles.forEach((v, i) => { if (v <= cap + 1e-9) F = i * 5; });
  return Math.max(0, 1 - F / 100);
}
function renderCap(d) {
  const b = d.bill, fee = d.plan.price_sar;
  if (!b.available) { $("p-cap").innerHTML = "<div class='hint'>سجل الاستهلاك قصير.</div>"; return; }
  const caps = [0, 25, 50, 100].map((x) => fee + x);
  const cap = fee + pprefs.cap;
  const p = pExceedP(b, cap, fee);
  const days = (iso) => (Date.parse(iso + "Z") - Date.parse(b.at + "Z")) / 864e5;
  const at = (share) => {  // when the data used reaches a share of the plan, at the last-7-day rate
    if (d.plan.general_gb == null) return null;
    const left = share * d.plan.general_gb - b.counted_gb;
    if (left <= 0) return "وصل";
    if (b.rate_gb_per_day <= 0.01) return null;
    const k = left / b.rate_gb_per_day;
    return k > b.days_left ? null : new Date(Date.parse(b.at + "Z") + k * 864e5).toISOString().slice(0, 19);
  };
  const alerts = [];
  [["a50", 0.5], ["a80", 0.8], ["a100", 1]].forEach(([k, s]) => { if (pprefs[k]) { const w = at(s); if (w) alerts.push([w, `استخدمت ${s * 100}% من بياناتك`]); } });
  if (pprefs.before && b.exceed_date && days(b.exceed_date) > 1) alerts.push([new Date(Date.parse(b.exceed_date + "Z") - 864e5).toISOString().slice(0, 19), "باقي يوم على ما تتعدى باقتك"]);
  if (b.bill_sar.p50 > cap) alerts.push(["وصل", `فاتورتك المتوقعة (${sarP(b.bill_sar.p50)}) فوق سقفك (${sarP(cap)})`]);
  alerts.sort((x, y) => (x[0] === "وصل" ? "" : x[0]).localeCompare(y[0] === "وصل" ? "" : y[0]));
  $("p-cap").innerHTML = `<div class="prefs">` +
    `<label>سقف فاتورتي <select id="pc-cap">${caps.map((c) => `<option value="${c - fee}" ${c === cap ? "selected" : ""}>${sarP(c)}${c === fee ? " (رسوم الباقة فقط)" : ""}</option>`).join("")}</select></label>` +
    `<div class="wi-out">احتمال فاتورتك تتعدى سقفك: <b>${pct(p)}</b>` + (p >= 0.5 ? " ⚠️" : " ✅") + `</div>` +
    `<label style="margin-top:12px">نبّهني لما:</label>` +
    [["a50", "أستخدم 50%"], ["a80", "أستخدم 80%"], ["a100", "تخلص بياناتي"], ["before", "قبل ما أتعدى باقتي بيوم"]].map(([k, l]) =>
      `<label class="chk"><input type="checkbox" data-k="${k}" ${pprefs[k] ? "checked" : ""}> ${l}</label>`).join("") + `</div>` +
    `<div class="alerts">${alerts.length ? alerts.map(([w, t]) => `<div class="alert ${w === "وصل" ? "" : "next"}"><small>${w === "وصل" ? "الحين" : fmtDate(w)}</small>${t}</div>`).join("")
      : "<div class='hint'>ما فيه تنبيهات قادمة قبل الفاتورة بهالإعدادات.</div>"}</div>`;
  const save = () => { localStorage.setItem(PPREF, JSON.stringify(pprefs)); renderCap(d); };
  $("pc-cap").onchange = () => { pprefs.cap = +$("pc-cap").value; save(); };
  document.querySelectorAll("#p-cap input[data-k]").forEach((x) => x.onchange = () => { pprefs[x.dataset.k] = x.checked; save(); });
}

function demo(btn, msg) {
  btn.outerHTML = `<div class="done">✅ ${msg} <small>(عرض تجريبي)</small></div>`;
}

// One request at a time in each group: "plan" (باقتك المناسبة) and "pay" (حلول المتأخرات).
// Picking another one in the same group asks first, because it cancels the earlier request.
let picks = {};  // group -> {key, name}; cleared when another customer is opened
const pickBtn = (group, key, name, label) =>
  `<button class="mini-btn" data-pick="${group}|${key}" data-name="${name}" data-label="${label}">${label}</button>`;
function pickRequest(group, key, name) {  // -> Promise<boolean>: true when this request is now the active one
  const cur = picks[group];
  if (cur && cur.key === key) return Promise.resolve(true);
  const go = () => { picks[group] = { key, name }; markPicks(); return true; };
  if (!cur) return Promise.resolve(go());
  return askConfirm(`عندك طلب سابق: <b>${cur.name}</b>.<br>لو أكّدت <b>${name}</b> بينلغي طلبك الأول.`).then((ok) => ok ? go() : false);
}
function markPicks() {
  document.querySelectorAll("[data-pick]").forEach((b) => {
    const [g, k] = b.dataset.pick.split("|"), on = !!picks[g] && picks[g].key === k;
    b.classList.toggle("picked", on);
    b.textContent = on ? "✅ تم الطلب (عرض تجريبي)" : b.dataset.label;
  });
}
function askConfirm(html) {
  return new Promise((resolve) => {
    const m = document.createElement("div");
    m.className = "modal";
    m.innerHTML = `<div class="modal-box" role="dialog" aria-modal="true"><b>متأكد؟</b><p>${html}</p>` +
      `<div class="modal-btns"><button class="mini-btn ok">أكّد</button><button class="mini-btn no">إلغاء</button></div></div>`;
    document.body.appendChild(m);
    const close = (v) => { m.remove(); resolve(v); };
    m.querySelector(".ok").onclick = () => close(true);
    m.querySelector(".no").onclick = () => close(false);
    m.onclick = (e) => { if (e.target === m) close(false); };
  });
}
document.addEventListener("click", (e) => {
  const b = e.target.closest ? e.target.closest("[data-pick]") : null;
  if (!b) return;
  const [g, k] = b.dataset.pick.split("|");
  pickRequest(g, k, b.dataset.name);
});
function renderFit(d) {
  const f = d.fit;
  if (!f.available) { $("p-fit").innerHTML = `<div class="hint">${f.reason}</div>`; return; }
  const n = f.need_per_30_days_gb;
  const box = (title, name, monthly, sub, cls = "", btn = "") => `<div class="plan-box ${cls}"><b class="t">${title}</b>${name}` +
    `<div class="p">${monthly} <small>ريال/شهر</small></div><small>${sub}</small>${btn}</div>`;
  const nov = (x) => `بدون تجاوز في ${pct(x.p_no_overage)} من الشهور`;
  const size = (x) => `${gbP(x.general_gb)} عام${x.social_gb === 0 ? "" : x.social_gb == null ? " + سوشيال مفتوح" : ` + ${x.social_gb} سوشيال`}`;
  // postpaid compares the operator's real postpaid plans only (no custom-sized plan, no plain prepaid move:
  // moving to prepaid is offered only with the arrears deduction, under حلول بدل الإيقاف)
  const cur = f.current_expected, best = f.best_existing, com = f.comfortable_existing;
  // a better plan lowers the coming bills only: the overdue amount stays, so it is said right under the advice
  const owed = d.payments.outstanding_sar;
  let h = `<div class="rec-main">${f.text}</div>` + (owed > 0 ? `<div class="note owed-note">⚠️ <b>انتبه:</b> عليك <b>${sarP(owed)}</b> متأخرات من فواتير سابقة (${owedFrom(d)}). ` +
    `تغيير الباقة يخفّض فواتيرك الجاية بس، وما يلغي المبلغ اللي عليك، ولازم تسدّده. شوف «متأخراتك: حلول بدل الإيقاف» تحت.</div>` : "") +
    `<div class="hint">احتياجك في الشهر: عام ${n.general.p50} GB (وقد يصل ${n.general.p80})، سوشيال ${n.social.p50} GB · من ${dayN(f.observed_days)}</div><div class="plan-cmp">`;
  h += box("باقتك الحالية", `${cur.name} · ${size(cur)}`, cur.expected_monthly_sar, `${nov(cur)} · رسومها ${sarP(cur.price_sar)}`);
  if (f.verdict === "switch") h += box(`<span class="tag">الأفضل لك</span> الأوفر من باقات مشغّلك`, `${best.name} · ${size(best)}`, best.expected_monthly_sar, nov(best), "best",
    pickBtn("plan", best.id || best.name, best.name, "أبيها"));
  else if (com && !com.is_current) h += box("خيار أريح", `${com.name} · ${size(com)}`, com.expected_monthly_sar, nov(com), "",
    pickBtn("plan", com.id || com.name, com.name, "أبيها"));
  h += `</div><div class="hint">${f.caveat}</div>`;
  $("p-fit").innerHTML = h;
}

// Installment options are hidden for now (team decision 2026-12-08); set true to bring them back.
const SHOW_INSTALLMENTS = false;
const rechargesN = (n) => n === 1 ? "دفعة وحدة" : n === 2 ? "دفعتين" : n <= 10 ? `${n} دفعات` : `${n} دفعة`;
// The suggested discount grows with consecutive recharges; with the arrears deduction until it is paid off.
function convertTiers(c) {
  const name = (x) => x.to === x.from ? (x.from === 1 ? "الدفعة الأولى" : `الدفعة ${x.from}`) : x.to ? `الدفعة ${x.from} و${x.to}` : `الدفعة ${x.from} وفوق`;
  const rows = c.discount_tiers.filter((x) => x.from <= c.recharges || x.to === null).map((x) => {
    const s = c.schedule.find((r) => r.recharge === x.from);
    return `<tr><td>${name(x)}</td><td class="disc">${x.discount_pct}%${x.bonus ? " + بيانات/دقائق هدية" : ""}</td><td>${x.price_sar.toFixed(2)}</td>` +
      `<td>${s ? `<b>${s.total_sar.toFixed(2)}</b>` : "—"}</td></tr>`; }).join("");
  return `<div class="hint" style="margin-top:8px"><b>خصم يزيد كل ما استمريت تدفع</b> (سعر مقترح):</div>` +
    `<table class="tiers"><thead><tr><th>الدفعة</th><th>الخصم</th><th>سعر الباقة</th><th>مع الاستقطاع</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<small>لو انقطعت عن الدفع، يرجع خصمك 5%.</small><br>`;
}

function renderOffers(d) {  const o = d.offers;
  $("p-offers-card").classList.toggle("hidden", !o.available);
  if (!o.available) return;
  if (o.evader) {
    $("p-offers").innerHTML = `<div class="rec-main">${o.text}</div><div class="wi-out">المبلغ المستحق: <b>${sarP(o.owed_sar)}</b></div>` +
      `<button class="mini-btn" onclick="demo(this,'تم السداد')">سدّد الحين</button>`;
    return;
  }
  let h = `<div class="rec-main">عليك <b>${sarP(o.owed_sar)}</b>. بدل ما يتوقف خطك، ${o.convert_to_prepaid ? "هذا الحل المقترح لك" : "اختر اللي يناسبك"}:</div>`;
  let k = 0;
  if (SHOW_INSTALLMENTS) {
    h += `<div class="hint">${o.rule}</div><h4>${++k}. قسّطها بدون فوائد</h4><div class="plan-cmp">` + o.installments.map((x) =>
      `<div class="plan-box ${x.recommended ? "best" : ""}">${x.recommended ? `<span class="tag">الأفضل لك</span>` : ""}<b class="t">${x.months} أشهر</b>` +
      `<div class="p">${x.installment_sar} <small>ريال/شهر</small></div><small>مع باقتك: ${sarP(x.monthly_total_sar)} بالشهر${x.affordable ? "" : " · أعلى من المناسب لك"}</small>` +
      pickBtn("pay", "inst" + x.months, `تقسيط ${x.months} أشهر`, "اختر") + `</div>`).join("") + `</div>` +
      (o.convert_to_prepaid ? `<div class="hint">وبعد ما تخلص الأقساط تقدر تحوّل لباقة مسبقة الدفع.</div>` : "");
    if (o.smaller_plan) { const s = o.smaller_plan;
      h += `<h4>${++k}. باقة أصغر + تقسيط</h4><div class="plan-box">انتقل لـ<b>${s.plan}</b> (${sarP(s.plan_monthly_sar)}) ووفّر ${sarP(s.saving_on_plan_sar)} بالشهر، وقسّط على ${s.months} أشهر: <b>${sarP(s.monthly_total_sar)}</b> بالشهر` +
        pickBtn("pay", "smaller", `باقة أصغر (${s.plan}) + تقسيط`, "اختر") + `</div>`; }
  }
  if (o.convert_to_prepaid) { const c = o.convert_to_prepaid;
    h += `<h4>${k ? ++k + ". " : ""}اشترك في باقة مسبقة الدفع وسدّد متأخراتك مع كل دفعة</h4><div class="plan-box custom">` +
      `باقة <b>${c.prepaid_plan}</b> (كل ${dayN(c.cycle_days)}) · سعرها ${sarP(c.price_sar)}<br>` +
      `ويُضاف لكل دفعة استقطاع <b>${pct(c.deduction_share)}</b> من متأخراتك (${sarP(c.deduction_sar)}) لين تخلص ${sarP(o.owed_sar)}: ` +
      `${rechargesN(c.recharges)}${c.last_deduction_sar !== c.deduction_sar ? `، والأخيرة ${sarP(c.last_deduction_sar)}` : ""}.` +
      convertTiers(c) + `وخطك يكمل <b>${c.keeps}</b>.` +
      pickBtn("pay", "convert", "التحويل لمسبق الدفع مع استقطاع المتأخرات", "حوّلني") + `</div>`; }
  else if (!SHOW_INSTALLMENTS) h += `<div class="wi-out">المبلغ المستحق: <b>${sarP(o.owed_sar)}</b></div><button class="mini-btn" onclick="demo(this,'تم السداد')">سدّد الحين</button>`;
  $("p-offers").innerHTML = h;
}

function renderPay(d) {
  const p = d.payments;
  $("p-pay").innerHTML = `<table><thead><tr><th>الفاتورة</th><th>المبلغ</th><th>الحالة</th><th>التأخير</th></tr></thead><tbody>` +
    p.bills.slice().reverse().map((x) => `<tr><td>${fmtDay(x.bill_date)}</td><td>${sarP(x.amount)}</td>` +
      `<td><span class="st ${PAY_CLS[x.status]}">${x.status_ar}</span>${x.status === "partial" ? ` <small>(${sarP(x.paid)})</small>` : ""}</td>` +
      `<td>${x.status === "not_due" ? `تستحق ${fmtDay(x.due)}` : !x.days_late ? "—"
        : x.status === "paid" ? `${dayN(x.days_late)} <small>(ضمن مهلة 3 أيام)</small>` : dayN(x.days_late)}</td></tr>`).join("") + `</tbody></table>` +
    `<div class="row"><span>المتأخرات</span><b>${p.outstanding_sar > 0 ? sarP(p.outstanding_sar) : "لا شيء 👌"}</b></div>` +
    (d.autopay ? "<div class='hint'>الدفع التلقائي مفعّل.</div>" : `<button class="mini-btn" onclick="demo(this,'تم تفعيل الدفع التلقائي')">فعّل الدفع التلقائي</button>`);
}

function renderWrap(d) {
  const w = d.wrap;
  if (!w.available) { $("p-wrap").innerHTML = "<div class='hint'>ما فيه شهر مكتمل بعد.</div>"; return; }
  $("p-wrap").innerHTML = `<div class="hint">من ${fmtDay(w.from)} إلى ${fmtDay(w.to)}</div><div class="dna">` +
    `<div class="kpi"><span>استخدمت</span><b>${w.total_gb} GB</b><small>${w.avg_gb_per_day} GB باليوم</small></div>` +
    `<div class="kpi"><span>أكثر يوم</span><b>${fmtDay(w.peak_day)}</b><small>${w.peak_gb} GB</small></div>` +
    `<div class="kpi"><span>السوشيال</span><b>${pct(w.social_share)}</b><small>من استهلاكك</small></div>` +
    `<div class="kpi"><span>فاتورته</span><b>${sarP(w.bill_sar)}</b><small>${w.days_above_avg} أيام فوق معدلك</small></div></div>`;
}


// ------------------------------------------------------------------ operator page
let poLoaded = false;
async function loadPostOperator() {
  if (poLoaded) return;
  poLoaded = true;
  const o = await api("/postpaid/operator");
  const bars = (items, color) => { const mx = Math.max(...items.map((x) => x[1]), 1);
    return items.map(([l, v, c]) => `<div class="row"><span>${l}</span><b>${v.toLocaleString("en")} عميل</b></div><div class="bar"><i style="width:${v / mx * 100}%;background:${c || color}"></i></div>`).join(""); };
  const sc = ["var(--g)", "var(--warn)", "var(--f)", "var(--bad)"];
  $("po-shock").innerHTML = `<div class="hint" style="margin:0 0 8px">فاتورة كل عميل المتوقعة مقارنة برسوم باقته.</div>` +
    bars(o.bill_shock.map((x, i) => [x.label, x.customers, sc[i]])) +
    `<div class="hint">${o.exceeding.toLocaleString("en")} من ${o.customers.toLocaleString("en")} عميل بيتعدون باقتهم، بتجاوز متوقع ${o.expected_overage_sar.toLocaleString("en")} ريال. نبّههم قبلها. · ${o.bill_method}</div>`;
  const segC = { "ملتزم": "var(--ok)", "ناسي": "var(--warn)", "متعسّر": "var(--bad)", "متهرّب": "#b0476b" };
  $("po-seg").innerHTML = bars(Object.entries(o.segments).map(([k, v]) => [k, v, segC[k]])) +
    `<div class="hint">ملتزم: لا شيء · ناسي: تذكير ودفع تلقائي · متعسّر: مسبق الدفع مع استقطاع من كل دفعة · متهرّب: تقييد مبكر.</div>`;
  const ov = o.overdue;
  $("po-overdue").innerHTML = `<div class="dna"><div class="kpi"><span>عملاء متأخرين</span><b>${ov.customers}</b></div>` +
    `<div class="kpi"><span>المتأخرات</span><b>${ov.owed_sar.toLocaleString("en")} ريال</b></div>` +
    `<div class="kpi"><span>يبقون بدل الإيقاف</span><b>${ov.kept_instead_of_suspended}</b><small>مسبق الدفع مع استقطاع / تذكير</small></div>` +
    `<div class="kpi"><span>تقييد مبكر</span><b>${ov.routes["تقييد مبكر"] || 0}</b><small>متهرّبين</small></div></div>` +
    `<div style="margin-top:10px">${bars(Object.entries(ov.routes).map(([k, v]) => [k, v]), "var(--cyan)")}</div>`;
  const lvl = { high: "bad", medium: "warn", low: "ok" };
  $("po-list").innerHTML = `<div class="item hint"><span>العميل · الباقة · السلوك</span><b>المؤشر · المتأخرات</b></div>` +
    o.risk_list.map((r) => `<div class="item" ${r.persona ? `data-c="${r.customer_id}"` : ""}><span>${r.persona ? `<b>${r.persona}</b> · ` : ""}<bdi>${r.customer_id}</bdi> · <bdi>${r.plan}</bdi> · ` +
      `<span class="st ${SEG_CLS[r.segment]}">${r.segment_ar}</span><br><small class="hint">${r.top_reason} → ${r.action}</small></span>` +
      `<b><span class="st ${lvl[r.level]}">${r.score}</span> · ${r.owed_sar ? sarP(r.owed_sar) : "—"}</b></div>`).join("") +
    `<div class="hint">عملاء العرض (بالأسماء) يفتحون صفحتهم بالضغط.</div>`;
  document.querySelectorAll("#po-list .item[data-c]").forEach((el) => el.onclick = () => {
    document.querySelector('.tab[data-view="customer"]').click(); custMenu(false); pickPost(el.dataset.c);
  });
  $("po-note").textContent = o.note;
}
