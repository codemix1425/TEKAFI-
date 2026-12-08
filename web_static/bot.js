// مساعد تكفي: a guided chat on the customer page. It invents no number: every answer reads the
// same API answers as the page (state.d: status, forecast, explain; state.ready: recommendations
// and plans). Purchases and plan changes are a demo: nothing is bought or changed.

const bot = { open: false, started: false, choice: null };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const sar = (x) => `${Number(x).toFixed(2).replace(/\.00$/, "")} ريال`;
const addonName = (o) => o.addons.length ? o.addons.map((a) => a.name).join(" + ") : "بدون شراء";

function botReset() {
  bot.started = false; bot.choice = null;
  if ($("bot-log")) { $("bot-log").innerHTML = ""; $("bot-chips").innerHTML = ""; }
  if (bot.open) home();
}

// ------------------------------------------------------------------ chat primitives
function say(html, who = "bot") {
  const m = document.createElement("div");
  m.className = `msg from-${who}`;  // not "bot": that is the window's own class
  m.innerHTML = html;
  $("bot-log").appendChild(m);
  $("bot-log").scrollTop = $("bot-log").scrollHeight;
}
function chips(list) {  // list of [label, handler]
  $("bot-chips").innerHTML = "";
  list.forEach(([label, fn]) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = () => { say(esc(label), "me"); fn(); };
    $("bot-chips").appendChild(b);
  });
}
const back = () => ["القائمة الرئيسية", home];
async function data(needRec = false) {
  let waited = false;
  const wait = () => { if (!waited) { say("لحظة، أحسب لك…"); waited = true; } };
  while (!state.d || (needRec && !state.ready)) { wait(); await new Promise((r) => setTimeout(r, 300)); }
  if (!needRec) return state.d;
  if (!state.d.rec) wait();
  return state.ready;
}

// ------------------------------------------------------------------ the short answers
function verdict(st, fc) {  // same rule as the page (answerOf in app.js), in the chat's words
  const [cls, w] = answerOf(st, fc);
  const say = { "لا، ما تكفي": "لا، ما تكفيك 😟", "لا، غالبًا ما تكفي": "لا، غالبًا ما تكفيك 😟",
    "يمكن ما تكفي": "يمكن ما تكفيك ⚠️", "نعم، تكفي غالبًا": "إيه، تكفيك غالبًا ✅" };
  return [cls, say[w] || w];
}
function whenOut(fc) {
  if (!fc.available) return "ما عندي سجل كافي أتوقع فيه";
  return fc.run_out_date ? `غالبًا <b>${fmtDate(fc.run_out_date.likely)}</b>` : "غالبًا <b>ما تنفد</b> قبل التجديد";
}
function summary(d) {
  const { st, fc } = d, [cls, v] = verdict(st, fc);
  const left = st.balance.general_mb == null ? "غير محدود" : gb(st.balance.general_mb);
  return `<div class="sum ${cls}"><b class="v">${v}</b>` +
    `<div><span>احتمال النفاد</span><b>${riskPct(st.risk)}</b></div>` +
    `<div><span>متى تنفد؟</span><b>${whenOut(fc)}</b></div>` +
    `<div><span>باقي على التجديد</span><b>${dayN(Math.round(st.cycle.days_left))}</b> <small>(${fmtDay(st.cycle.renewal)})</small></div>` +
    `<div><span>باقي من الإنترنت العام</span><b>${left}</b></div></div>`;
}

// ------------------------------------------------------------------ flows
async function home() {
  if (state.mode === "post") return postHome();
  const d = await data();
  const name = state.names ? state.names[d.cid] : "";
  if (!bot.started) {
    say(`هلا${name ? " " + esc(name) : ""} 👋 أنا مساعد <b>تكفي؟</b>. هذا وضع باقتك <b>${esc(d.st.plan.name)}</b> الحين:`);
    bot.started = true;
  } else say("هذا وضع باقتك الحين:");
  say(summary(d));
  say("وش تبي نسوي؟");
  menu();
}
function menu() {
  if (state.mode === "post") return postMenu();
  chips([["وش أسوي الحين؟", now], ["أبي أجدد", renew], ["أبي أشتري إضافة", addons],
    ["وش الباقة المناسبة لي؟", plans], ["ليش؟", why], ["نبّهني قبل النفاد", alerts]]);
}

async function now() {
  const d = await data(true), r = d.rec, b = r.daily_budget_without_buying;
  if (!r.available) { say(esc(r.reason)); return chips([back()]); }
  say(esc(r.text));
  say(`لو ما تبي تشتري شي: خلك تحت <b>${gb(b.general_mb_per_day)}</b> عام باليوم` +
    (b.social_mb_per_day == null ? "" : ` و<b>${gb(b.social_mb_per_day)}</b> سوشيال`) + ` لمدة ${dayN(b.days_left)}.`);
  const c = [];
  if (r.action === "buy") c.push([`أشتري ${addonName(r.recommended)}`, () => confirmAddon(r.recommended)], ["خيارات ثانية", addons]);
  c.push(["أبي أجدد", renew], back());
  chips(c);
}

async function addons() {
  const d = await data(true), r = d.rec;
  if (!r.available) { say(esc(r.reason)); return chips([back()]); }
  if (r.action !== "buy") {
    say(`باقتك تكفيك حتى التجديد في <b>${pct(r.no_purchase.p_lasts)}</b> من السيناريوهات، فما تحتاج تشتري شي الحين 👌`);
    return chips([["وش الباقة المناسبة لي؟", plans], back()]);
  }
  const opts = [r.recommended, ...r.alternatives].slice(0, 3);
  say("هذي أرخص الحلول اللي تكفيك حتى التجديد (الأول هو الأفضل لك):<br>" + opts.map((o, i) =>
    `${i ? "▫️" : "⭐"} <b>${esc(addonName(o))}</b> · ${sar(o.cost_sar)} · يكفي في ${pct(o.p_lasts)}`).join("<br>"));
  chips([...opts.map((o, i) => [`${i ? "" : "⭐ "}${addonName(o)} · ${sar(o.cost_sar)}`, () => confirmAddon(o)]), back()]);
}
function confirmAddon(o) {
  say(`تأكيد: تشتري <b>${esc(addonName(o))}</b> بـ <b>${sar(o.cost_sar)}</b>؟`);
  chips([["أكّد الشراء", () => {
    say(`✅ تم! (عرض تجريبي، ما فيه خصم حقيقي)<br>مع هذي الإضافة باقتك تكفي حتى التجديد في <b>${pct(o.p_lasts)}</b> من السيناريوهات.`);
    chips([["وش الباقة المناسبة لي؟", plans], ["نبّهني قبل النفاد", alerts], back()]);
  }], ["لا، رجوع", addons]]);
}

async function renew() {
  const d = await data(true), { st, fc, rec } = d;
  say(`تجديدك القادم <b>${fmtDate(st.cycle.renewal)}</b> (باقي ${dayN(Math.round(st.cycle.days_left))}).<br>` +
    `باقتك الحالية <b>${esc(st.plan.name)}</b> بـ ${sar(st.plan.price_sar)} لكل ${dayN(st.plan.cycle_days)}.`);
  if (fc.available && fc.run_out_date) {
    const gap = (Date.parse(st.cycle.renewal + "Z") - Date.parse(fc.run_out_date.likely + "Z")) / 864e5;
    if (gap >= 0.5) say(`⚠️ باقتك غالبًا تنفد قبل التجديد بـ <b>${dayN(Math.round(gap))}</b>.`);
  }
  const c = [["أجدد باقتي الحالية الحين", () => confirmRenew(st)]];
  if (rec.available && rec.action === "buy") {
    const cheaper = rec.recommended.cost_sar < st.plan.price_sar;
    say(cheaper ? `💡 بدل التجديد المبكر: إضافة <b>${esc(addonName(rec.recommended))}</b> بـ ${sar(rec.recommended.cost_sar)} تكفيك لين موعد التجديد، وأرخص من تجديد الباقة.`
      : `💡 أرخص إضافة تكفيك لين التجديد بـ ${sar(rec.recommended.cost_sar)}.`);
    c.push([`أشتري ${addonName(rec.recommended)} بدل`, () => confirmAddon(rec.recommended)]);
  }
  c.push(["أنتقل لباقة أنسب", plans], back());
  chips(c);
}
function confirmRenew(st) {
  say(`تأكيد: تجدد <b>${esc(st.plan.name)}</b> الحين بـ <b>${sar(st.plan.price_sar)}</b>؟<br><small>التجديد المبكر يبدأ دورة جديدة من اليوم؛ شيّك على شروط مشغّلك بخصوص الرصيد المتبقي.</small>`);
  chips([["أكّد التجديد", () => { say("✅ تم التجديد (عرض تجريبي). دورتك الجديدة تبدأ من اليوم."); chips([["وش الباقة المناسبة لي؟", plans], back()]); }],
    ["لا، رجوع", renew]]);
}

async function plans() {
  const d = await data(true), p = d.plans;
  if (!p.available) { say(esc(p.reason)); return chips([back()]); }
  const n = p.need_per_30_days_gb;
  say(`من استهلاكك (${dayN(p.observed_days)}) تحتاج بالشهر تقريبًا <b>${n.general.p50} GB عام</b> و<b>${n.social.p50} GB سوشيال</b>.<br>` +
    `باقتك الحالية تكلفك فعليًا (مع الإضافات) حوالي <b>${sar(p.current_expected.expected_monthly_sar)}</b> بالشهر.`);
  say("عشان أختار لك، وش أهم شي عندك؟");
  chips([["الأرخص 💰", () => offer(p, "cheap")], ["ما أبي أشتري إضافات 😌", () => offer(p, "comfort")],
    ["باقة على مقاسي ✂️", () => offer(p, "custom")], ["قارن لي الكل", () => compare(p)], back()]);
}
function planLine(x) {
  const size = `${x.general_gb == null ? "∞" : x.general_gb} GB عام${x.social_gb ? ` + ${x.social_gb} سوشيال` : x.social_gb === null ? " + سوشيال مفتوح" : ""}`;
  return `<b>${esc(x.name || "باقة على مقاسك")}</b> · ${size}<br>تكلفتك المتوقعة <b>${sar(x.expected_monthly_sar)}</b>/شهر · تكفي بدون إضافات في ${pct(x.p_no_addon)} من الشهور`;
}
function offer(p, kind) {
  const cur = p.current_expected;
  let x, note = "";
  if (kind === "cheap") x = [...p.options].sort((a, b) => a.expected_monthly_sar - b.expected_monthly_sar)[0];
  else if (kind === "comfort") x = p.comfortable_existing || [...p.options].sort((a, b) => b.p_no_addon - a.p_no_addon || a.expected_monthly_sar - b.expected_monthly_sar)[0];
  else { x = { ...p.custom, name: "باقة على مقاسك" }; note = `<br><small>${CUSTOM_NOTE}</small>`; }
  if (x.is_current) {
    say(`باقتك الحالية هي الأنسب لهذا الطلب 👍<br>${planLine(x)}`);
    return chips([["خيار ثاني", () => plans()], back()]);
  }
  const diff = cur.expected_monthly_sar - x.expected_monthly_sar;
  say(`أنصحك بـ:<br>${planLine(x)}${note}<br>` + (diff > 0.5 ? `💰 توفّر حوالي <b>${sar(diff)}</b> بالشهر.` : diff < -0.5 ? `أغلى بـ ${sar(-diff)} بالشهر، لكنها أريح.` : "نفس تكلفتك تقريبًا."));
  if (x.cycle_days > 31) say(`<small>تنبيه: مدتها ${dayN(x.cycle_days)} وتدفع ${sar(x.price_sar)} مقدمًا.</small>`);
  chips([[kind === "custom" ? "أطلب هذي الباقة" : "أختار هذي الباقة", () => choosePlan(x, kind)], ["خيار ثاني", () => plans()], back()]);
}
function compare(p) {
  const rows = [...p.options].sort((a, b) => a.expected_monthly_sar - b.expected_monthly_sar).slice(0, 4);
  say(rows.map((x) => `${x.is_current ? "📍" : "▫️"} ${planLine(x)}`).join("<hr>") + `<hr>✂️ ${planLine({ ...p.custom, name: "باقة على مقاسك" })}`);
  chips([...rows.filter((x) => !x.is_current).slice(0, 3).map((x) => [`أختار ${x.name}`, () => choosePlan(x, "existing")]),
    ["أختار الباقة على مقاسي", () => choosePlan({ ...p.custom, name: "باقة على مقاسك" }, "custom")], back()]);
}
async function choosePlan(x, kind) {
  const st = state.d.st, group = "preplan:" + state.cid;  // one plan request at a time, per customer
  const name = kind === "custom" ? "باقة على مقاسك" : x.name;
  const ok = await pickRequest(group, kind === "custom" ? "custom" : (x.id || x.name), name);
  if (!ok) say(`تمام، طلبك الأول (<b>${esc(picks[group].name)}</b>) باقي على حاله.`);
  else say(kind === "custom"
    ? `✅ سجّلنا طلبك لـ<b>باقة على مقاسك</b> (عرض تجريبي). نبلّغك لما تتوفر بسعرها النهائي.`
    : `✅ تم تسجيل طلب التحويل إلى <b>${esc(x.name)}</b> (عرض تجريبي). يبدأ مع تجديدك <b>${fmtDay(st.cycle.renewal)}</b> عشان ما تخسر رصيدك الحالي.`);
  chips([["وش أسوي لين التجديد؟", now], ["نبّهني قبل النفاد", alerts], back()]);
}

async function why() {
  const d = await data(), ex = d.ex;
  const up = ex.raises_risk.slice(0, 3).map((r) => `🔺 ${esc(r.text)}`), down = ex.lowers_risk.slice(0, 2).map((r) => `🔻 ${esc(r.text)}`);
  say(`أكثر الأشياء اللي ${d.st.risk.probability >= 0.5 ? "ترفع" : "تؤثّر على"} احتمال النفاد عندك:<br>${up.join("<br>") || "—"}` +
    (down.length ? `<br><br>واللي تخفّفه:<br>${down.join("<br>")}` : ""));
  chips([["وش أسوي الحين؟", now], back()]);
}

function alerts() {
  const s = state.presets ? state.presets.sensitivity.find((x) => x.key === prefs.sens) : null;
  say(`تنبيهاتك الحين: حساسية <b>${s ? esc(s.name) : "—"}</b>` + (prefs.days ? ` · قبل النفاد بـ <b>${dayN(prefs.days)}</b>` : "") +
    (prefs.bal ? ` · لما يبقى <b>${prefs.bal}%</b>` : "") + ".<br>متى تبيني أنبّهك؟");
  const set = (k, v, txt) => () => {
    prefs[k] = v; localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); initPrefs(); renderAlerts();
    say(`✅ تمام، ${txt}.`); chips([["نبّهني قبل النفاد", alerts], back()]);
  };
  chips([["قبل النفاد بيوم", set("days", 1, "بنبّهك قبل النفاد المتوقع بيوم")], ["قبل النفاد بيومين", set("days", 2, "بنبّهك قبل النفاد المتوقع بيومين")],
    ["لما يبقى 20%", set("bal", 20, "بنبّهك لما يبقى 20% من إنترنتك العام")], ["تنبيه مبكر (حساس)", set("sens", "early", "التنبيه صار مبكر")],
    ["إعدادات أكثر", () => { toggleBot(false); $("al-sens").scrollIntoView({ behavior: "smooth", block: "center" }); }], back()]);
}

// ------------------------------------------------------------------ free text (keywords)
const INTENTS = [[/(تكفي|يكفي|تكفيني|وضع|باقتي)/, home], [/(متى|تخلص|تنفد|ينفد|نفاد)/, home], [/(جدد|تجديد|أجدد|اجدد)/, renew],
  [/(باق|انتقل|أغير|اغير|مناسب|أوفر|اوفر)/, plans], [/(إضاف|اضاف|أشتري|اشتري|شراء)/, addons], [/(ليش|ليه|سبب|لماذا)/, why],
  [/(نبه|نبّه|تنبيه|ذكرني|ذكّرني)/, alerts], [/(أسوي|اسوي|انصح|أنصح|توصي)/, now]];
function typed(text) {
  const t = text.trim();
  if (!t) return;
  say(esc(t), "me");
  const hit = (state.mode === "post" ? POST_INTENTS : INTENTS).find(([re]) => re.test(t));
  if (hit) hit[1]();
  else { say("ما فهمت عليك 🙏 اختر من الخيارات تحت."); menu(); }
}

// ------------------------------------------------------------------ postpaid (مفوتر) section
async function postData() {
  let waited = false;
  while (!state.post) { if (!waited) { say("لحظة، أجهّز فاتورتك…"); waited = true; } await new Promise((r) => setTimeout(r, 300)); }
  return state.post;
}
async function postHome() {
  const d = await postData(), b = d.bill, owed = d.payments.outstanding_sar;
  if (!bot.started) { say(`هلا ${esc(d.persona)} 👋 أنا مساعد <b>تكفي؟</b> لعملاء المفوتر. هذا وضع فاتورتك:`); bot.started = true; }
  else say("هذا وضع فاتورتك الحين:");
  const cls = owed > 0 ? "bad" : (b.p_overage >= 0.5 ? "warn" : "ok");
  const v = owed > 0 ? `عليك متأخرات ${sar(owed)} ⚠️` : b.p_overage >= 0.5 ? "فاتورتك بتطلع أعلى من رسوم باقتك ⚠️" : "فاتورتك على المعتاد ✅";
  say(`<div class="sum ${cls}"><b class="v">${v}</b>` +
    (owed > 0 ? `<div><span>المتأخرات من</span><b>${owedFrom(d)}</b></div>` : "") +
    `<div><span>${owed > 0 ? "فاتورتك الجاية (لحالها)" : "فاتورتك المتوقعة"}</span><b>${sar(b.bill_sar.p50)}</b></div>` +
    `<div><span>متى متوقع تتعدى باقتك؟</span><b>${b.already_exceeded ? "تعديتها" : b.exceed_date ? fmtDate(b.exceed_date) : "غالبًا ما تتعداها"}</b></div>` +
    `<div><span>باقي على الفاتورة</span><b>${dayN(Math.round(b.days_left))}</b> <small>(${fmtDay(b.bill_date)})</small></div>` +
    `<div><span>خطر تتجاوز باقتك</span><b class="lvl ${OVER_LEVEL(b.p_overage, owed)[0]}">${OVER_LEVEL(b.p_overage, owed)[1]}</b></div>` +
    `<div><span>رسوم باقتك</span><b>${sar(d.plan.price_sar)}</b></div></div>`);
  say("وش تبي نسوي؟");
  postMenu();
}
function postMenu() {
  const d = state.post, c = [["كم بتطلع فاتورتي؟", postBill], ["ليش فاتورتي كذا؟", postWhy], ["حط لي سقف", postCap],
    ["وش الباقة المناسبة لي؟", postPlans]];
  if (d && d.payments.outstanding_sar > 0) c.unshift(["عندي متأخرات", postOwed]);
  if (d && d.offers.available && d.offers.convert_to_prepaid) c.push(["أبي أحوّل لمسبق الدفع", postToPrepaid]);  // a suggestion for struggling payers only
  c.push(["نبّهني", postAlerts]);
  chips(c);
}
async function postBill() {
  const d = await postData(), b = d.bill, owed = d.payments.outstanding_sar, L = OVER_LEVEL(b.p_overage, owed);
  const range = b.bill_sar.p10 === b.bill_sar.p90 ? "، وهي رسوم باقتك بس لأن استهلاكك ضمنها" : `، وممكن تكون بين ${sar(b.bill_sar.p10)} و${sar(b.bill_sar.p90)}`;
  say(`فاتورتك الجاية (${fmtDay(b.bill_date)}) غالبًا <b>${sar(b.bill_sar.p50)}</b>${range}.<br>` +
    `رسوم باقتك ${sar(d.plan.price_sar)}` + `. خطر تتجاوز باقتك: <b class="lvl ${L[0]}">${L[1]}</b> (${L[2]}).` +
    (b.usual_bill_sar ? `<br>فاتورتك المعتادة ${sar(b.usual_bill_sar)}.` : "") +
    (owed > 0 ? `<br>⚠️ وهذا غير المتأخرات <b>${sar(owed)}</b> من فواتير سابقة (${owedFrom(d)}): لو ما سددتها، المجموع ${sar(b.bill_sar.p50 + owed)}.` : ""));
  chips([["ليش فاتورتي كذا؟", postWhy], ["كيف أخفّضها؟", postLower], back()]);
}
async function postWhy() {
  const d = await postData();
  say("الأسباب:<br>" + d.why.map((w) => `▫️ ${esc(w)}`).join("<br>"));
  chips([["كيف أخفّضها؟", postLower], back()]);
}
async function postLower() {
  const d = await postData(), b = d.bill, f = d.fit;
  const tips = [];
  if (f.available && f.verdict === "switch") tips.push(`انتقل لـ<b>${esc(f.best_existing.name)}</b>: توفّر نحو ${sar(f.monthly_saving_sar)} بالشهر`);

  say(tips.length ? "تقدر تخفّضها كذا:<br>" + tips.map((t) => `💡 ${t}`).join("<br>") : "فاتورتك أصلًا على قد استهلاكك 👌");
  const c = [];
  c.push(["وش الباقة المناسبة لي؟", postPlans], back());
  chips(c);
}
async function postCap() {
  const d = await postData(), fee = d.plan.price_sar;
  say(`كم أقصى مبلغ تبي فاتورتك توصله؟ (رسوم باقتك ${sar(fee)})`);
  chips([0, 25, 50, 100].map((x) => [sar(fee + x), () => {
    pprefs.cap = x; localStorage.setItem(PPREF, JSON.stringify(pprefs)); renderCap(d);
    const p = pExceedP(d.bill, fee + x, fee);
    say(`✅ سقفك ${sar(fee + x)}. احتمال فاتورتك تتعداه هالشهر <b>${pct(p)}</b>` + (p >= 0.5 ? "، وبنبّهك قبلها." : "."));
    postMenu();
  }]).concat([back()]));
}
async function postPlans() {
  const d = await postData(), f = d.fit;
  if (!f.available) { say(esc(f.reason)); return chips([back()]); }
  say(`من استهلاكك تحتاج بالشهر تقريبًا <b>${f.need_per_30_days_gb.general.p50} GB</b> عام و<b>${f.need_per_30_days_gb.social.p50} GB</b> سوشيال.<br>` +
    `باقتك الحالية تكلفك فعليًا حوالي <b>${sar(f.current_expected.expected_monthly_sar)}</b> بالشهر.<br>` +
    (d.payments.outstanding_sar > 0 ? `⚠️ <b>انتبه:</b> عليك <b>${sar(d.payments.outstanding_sar)}</b> متأخرات (${owedFrom(d)}). تغيير الباقة ما يلغيها، ولازم تسدّدها.<br>` : "") +
    `وش أهم شي عندك؟`);
  const pick = (x, label) => () => {
    if (x.is_current) { say(`باقتك الحالية هي الأنسب لهذا 👍`); return postMenu(); }
    const diff = f.current_expected.expected_monthly_sar - x.expected_monthly_sar;
    say(`أنصحك بـ <b>${esc(x.name)}</b>: تكلفتك المتوقعة <b>${sar(x.expected_monthly_sar)}</b>/شهر، بدون تجاوز في ${pct(x.p_no_overage)} من الشهور.` +
      (diff > 0.5 ? ` 💰 توفّر ${sar(diff)} بالشهر.` : diff < -0.5 ? ` أغلى بـ${sar(-diff)} لكن أريح.` : ""));
    chips([[label, botPick("plan", x.id || x.name, x.name,
      `✅ سجّلنا طلب التحويل إلى <b>${esc(x.name)}</b>، يبدأ مع فاتورتك الجاية (عرض تجريبي).` +
      (d.payments.outstanding_sar > 0 ? `<br>⚠️ ولا تنسى متأخراتك <b>${sar(d.payments.outstanding_sar)}</b>: باقية عليك لين تسدّدها.` : ""))], ["خيار ثاني", postPlans], back()]);
  };
  chips([["الأرخص 💰", pick(f.best_existing, "أبي هذي")], ["بدون رسوم تجاوز 😌", pick(f.comfortable_existing, "أبي هذي")], back()]);
}
// requests from the chat follow the page's one-at-a-time rule (pickRequest in postpaid.js)
const botPick = (group, key, name, done) => () => pickRequest(group, key, name).then((ok) => {
  say(ok ? done : `تمام، طلبك الأول (<b>${esc(picks[group].name)}</b>) باقي على حاله.`);
  postMenu();
});
async function postToPrepaid() {  // moving to prepaid comes only with the arrears deduction (struggling payers)
  const d = await postData(), o = d.offers;
  if (o.available && o.convert_to_prepaid) return postConvert();
  say("التحويل لمسبق الدفع نقترحه بس للي يواجهون صعوبة في السداد. وضعك ما يحتاجه، وتقدر تختار باقة مفوتر أنسب لك 👇");
  chips([["وش الباقة المناسبة لي؟", postPlans], back()]);
}async function postOwed() {
  const d = await postData(), o = d.offers;
  if (!o.available) { say("ما عليك متأخرات 👌"); return postMenu(); }
  if (o.evader) { say(`${esc(o.text)}<br>المبلغ: <b>${sar(o.owed_sar)}</b>`); return chips([["سدّد الحين", () => { say("✅ تم السداد (عرض تجريبي)."); postMenu(); }], back()]); }
  if (o.convert_to_prepaid && !SHOW_INSTALLMENTS) { say(`عليك <b>${sar(o.owed_sar)}</b>. ما راح نوقف خطك، وهذا الحل المقترح لك:`); return postConvert(); }
  if (!SHOW_INSTALLMENTS) { say(`عليك <b>${sar(o.owed_sar)}</b>. سدّدها الحين عشان ما تتقيد خدماتك.`);
    return chips([["سدّد الحين", () => { say("✅ تم السداد (عرض تجريبي)."); postMenu(); }], back()]); }
  say(`عليك <b>${sar(o.owed_sar)}</b>. ما راح نوقف خطك، عندك خيارات:`);
  const rec = o.installments.find((x) => x.recommended);
  const c = o.installments.map((x) => [`${x.recommended ? "⭐ " : ""}قسّط ${x.months} أشهر · ${sar(x.installment_sar)}`,
    botPick("pay", "inst" + x.months, `تقسيط ${x.months} أشهر`,
      `✅ تم تفعيل التقسيط: ${x.months} أشهر × ${sar(x.installment_sar)} بدون فوائد. خطك شغّال (عرض تجريبي).`)]);
  if (rec) say(`⭐ الأفضل لك: <b>${rec.months} أشهر</b> بقسط ${sar(rec.installment_sar)} (${esc(o.rule)}).`);
  if (o.smaller_plan) { const s = o.smaller_plan;
    c.push([`باقة أصغر + تقسيط`, botPick("pay", "smaller", `باقة أصغر (${s.plan}) + تقسيط`,
      `✅ انتقلنا لـ<b>${esc(s.plan)}</b> وقسّطنا على ${s.months} أشهر: ${sar(s.monthly_total_sar)} بالشهر (عرض تجريبي).`)]); }
  if (o.convert_to_prepaid) c.push(["البديل: مسبق الدفع مع استقطاع", postConvert]);
  c.push(back());
  chips(c);
}
async function postConvert() {
  const d = await postData(), c = d.offers.convert_to_prepaid;
  const tier = (x) => `${x.to === x.from ? (x.from === 1 ? "الدفعة الأولى" : `الدفعة ${x.from}`) : x.to ? `الدفعة ${x.from} و${x.to}` : `الدفعة ${x.from} وفوق`}: ` +
    `<b>خصم ${x.discount_pct}%</b>${x.bonus ? " + بيانات/دقائق هدية" : ""} → ${sar(x.price_sar)}`;
  say(`1️⃣ تشترك في باقة <b>${esc(c.prepaid_plan)}</b> (كل ${dayN(c.cycle_days)}) · سعرها ${sar(c.price_sar)}<br>` +
    `2️⃣ مع كل دفعة يُستقطع <b>${pct(c.deduction_share)}</b> من متأخراتك (${sar(c.deduction_sar)}) لين تخلص ${sar(d.offers.owed_sar)}: ${rechargesN(c.recharges)}<br>` +
    `3️⃣ خصمك يزيد كل ما استمريت تدفع (سعر مقترح):<br>${c.discount_tiers.map(tier).join("<br>")}<br>` +
    `<small>أول دفعة مع الاستقطاع ${sar(c.per_recharge_total_sar)}. لو انقطعت عن الدفع يرجع خصمك 5%. وخطك بنفس الرقم، بدون إيقاف وبدون عقد.</small>`);
  chips([["أكّد التحويل", botPick("pay", "convert", "التحويل لمسبق الدفع مع استقطاع المتأخرات",
    "✅ تم! خطك صار مسبق الدفع بنفس الرقم، وبدون إيقاف (عرض تجريبي).")], SHOW_INSTALLMENTS ? ["خيارات ثانية", postOwed] : back()]);
}function postAlerts() {
  say("متى تبيني أنبّهك؟");
  const set = (k, txt) => () => { pprefs[k] = true; localStorage.setItem(PPREF, JSON.stringify(pprefs)); if (state.post) renderCap(state.post); say(`✅ تمام، ${txt}.`); postMenu(); };
  chips([["لما أستخدم 80%", set("a80", "بنبّهك لما تستخدم 80% من بياناتك")], ["لما تخلص بياناتي", set("a100", "بنبّهك لما تخلص بياناتك")],
    ["قبل التجاوز بيوم", set("before", "بنبّهك قبل ما تتعدى باقتك بيوم")],
    ["إعدادات أكثر", () => { toggleBot(false); $("p-cap").scrollIntoView({ behavior: "smooth", block: "center" }); }], back()]);
}
const POST_INTENTS = [[/(متأخر|سداد|أسدد|اسدد|ادفع|أدفع|ديون|دين|قسط|تقسيط)/, postOwed], [/(مسبق)/, postToPrepaid],
  [/(فاتور|كم|بتطلع)/, postBill], [/(ليش|ليه|سبب)/, postWhy], [/(سقف|حد)/, postCap], [/(باق|مناسب|أوفر|اوفر|أغير|اغير)/, postPlans],
  [/(نبه|نبّه|تنبيه)/, postAlerts], [/(خفض|أخفض|اخفض|أوفر)/, postLower]];

// ------------------------------------------------------------------ widget
function toggleBot(open = !bot.open) {
  bot.open = open;
  $("bot").classList.toggle("hidden", !open);
  $("bot-fab").classList.toggle("on", open);
  document.body.classList.toggle("bot-open", open);  // phone: the page behind stays still
  if (open && !bot.started) home();
  // on a phone, focusing the input pops the keyboard and shifts the screen: only focus on wide screens
  if (open && window.innerWidth > 560) setTimeout(() => $("bot-in").focus(), 50);
}
(function mountBot() {
  document.body.insertAdjacentHTML("beforeend",
    `<button id="bot-fab" class="bot-fab" aria-label="مساعد تكفي"><span class="i">💬</span><span class="x">✕</span></button>` +
    `<section id="bot" class="bot hidden" aria-label="مساعد تكفي">` +
    `<header><img src="static/icon.svg" class="bot-ico" alt=""><div><b>مساعد تكفي</b><small>يرد من بيانات باقتك نفسها</small></div><button id="bot-close" aria-label="إغلاق">✕</button></header>` +
    `<div id="bot-log" class="bot-log"></div><div id="bot-chips" class="bot-chips"></div>` +
    `<form id="bot-form"><input id="bot-in" placeholder="اكتب سؤالك… مثل: متى تخلص باقتي؟" autocomplete="off"><button aria-label="إرسال">➤</button></form></section>`);
  $("bot-fab").onclick = () => toggleBot();
  $("bot-close").onclick = () => toggleBot(false);
  $("bot-form").onsubmit = (e) => { e.preventDefault(); typed($("bot-in").value); $("bot-in").value = ""; };
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.body.classList.toggle("op-view", b.dataset.view === "operator");
    if (b.dataset.view === "operator") toggleBot(false);
  }));
})();
