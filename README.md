# تكفي؟ | Will It Last?

الخطة والتقدم في [PLAN.md](PLAN.md).

## تشغيل العرض (أمر واحد)
```bash
uv sync
uv run uvicorn takfi.api.main:app --port 8000   # افتح http://localhost:8000 (الواجهة) و /docs (الـAPI)
```
يحتاج `data/generated/n10000/` (البيانات والنماذج و`p1/`). نموذج التنبيه هو النسخة E، والتفاصيل في PLAN.md («التقييم النهائي»).

## قسم المفوتر (إضافة، مسبق الدفع بدون تغيير)
زر «مسبق الدفع | مفوتر» في الهيدر. الكود في `src/takfi/postpaid/` و`web_static/postpaid.js`، والاختبارات في `tests/test_postpaid.py`.
- **الأسعار حقيقية:** `configs/postpaid_catalog.yaml` من مواقع المشغّلين الرسمية (7 ديسمبر 2026)، والتجاوز بأسعار إضافات المشغّل.
- **توقع الفاتورة:** نفس مسارات مونت كارلو حق مسبق الدفع: الاستهلاك لين الحين + كل مسار → فاتورة، والنتيجة P10/P50/P90 واحتمال التجاوز وتاريخه.
- **الباقة المناسبة:** نفس طريقة `plan_fit` على باقات المفوتر الحقيقية فقط (بدون باقة على المقاس، وبدون اقتراح مسبق الدفع العادي)، مع تنبيه بالمتأخرات لو عليه فلوس.
- **سجل الدفع ومؤشر خطر السداد:** اصطناعي وتوضيحي، والقواعد معلنة في `core.py`.
- **حلول بدل الإيقاف:** تقسيط بدون فوائد، وباقة أصغر + تقسيط. والتحويل لمسبق الدفع اقتراح للمتعسّرين فقط: يشترك في باقة مسبقة الدفع، ويُضاف لكل دفعة استقطاع 15–25% من المتأخرات لين تخلص (أكبر نسبة ما تتعدى 25% من فاتورته المعتادة)، مع خصم مقترح يزيد مع الدفع المتواصل: الدفعة الأولى 5%، الثانية والثالثة 10%، الرابعة وفوق 15% + مكافأة بيانات/دقائق (ينقطع الدفع → يرجع 5%). خيارات التقسيط مخفية مؤقتًا في الواجهة (`SHOW_INSTALLMENTS` في postpaid.js).
- **تحديث بيانات المفوتر في الموقع:** `uv run python -m takfi.api.export_static --postpaid-only`.

## نسخة ثابتة للموقع (بدون سيرفر Python)
```bash
uv run python -m takfi.api.export_static          # -> site/ (6 عملاء عرض، ~10 دقائق، ~3.3MB)
cd site; python -m http.server 8080               # تجربة محلية: http://localhost:8080
```
ارفع مجلد `site/` كاملًا (index.html و static/ و data/) على أي استضافة ثابتة (Netlify / GitHub Pages / Vercel) أو ضعه في iframe.
لازم يُفتح عبر http وليس بالنقر المزدوج (file://). كل JSON فيه هو جواب الـAPI نفسه محسوبًا مسبقًا.

ميزتان في واجهة العميل:
- **باقتك المناسبة** (`/customers/{cid}/plans`، `decision/plan_fit.py`): احتياجك لكل 30 يوم (P50/P80) من أيامك الكاملة، ثم تكلفة كل باقة لنفس المشغّل مع أرخص إضافات تسد العجز، وأوفر باقة موجودة، وأريح باقة (بدون إضافة ≥80%)، وباقة مخصّصة بسعر تقديري من منحنى أسعار المشغّل (ليس عرضًا).
- **تنبيهاتي** (`/alert-presets` و`/customers/{cid}/risk-timeline`): العميل يختار الحساسية (مبكر/متوازن/هادئ مع أرقامها على Test)، وكم يوم قبل النفاد، ونسبة الرصيد المتبقي، والتكرار؛ تُحفظ في المتصفح.

## التقييم النهائي
```bash
uv run python -m takfi.evaluation.final_d --name n10000 --step build-test   # تم: جدول Test بالكود المصحح
uv run python -m takfi.evaluation.final_d --name n10000 --step freeze       # تم: التجميد
uv run python -m takfi.evaluation.final_d --name n10000 --step final        # تم مرة واحدة: p1/evaluation_final_d.md
uv run python -m takfi.models.p11 --name n10000 --step train|check|test     # النسخة E (الإصلاح)، وTest لاحق
uv run python -m takfi.business.impact                                       # محاكي الأثر التجاري
```

```bash
uv sync
uv run pytest
uv run python -m takfi.generator.cases                 # حالات كل مشغّل في data/cases و docs/cases
uv run python -m takfi.generator.cases --show mob_75-B  # حالة واحدة يومًا بيوم
```

## المولّد (المرحلة 2)
```bash
uv run python -m takfi.generator.run            # 100 عميل، seed 42 -> data/generated/default
uv run python -m takfi.validation.report        # تقرير الجودة والفحوصات
uv run streamlit run streamlit_app/app.py       # صفحة فحص العملاء
```

## التقييم والحساسية (المرحلة 4 و4أ)
```bash
uv run python -m takfi.generator.run --n 10000 --name n10000
uv run python -m takfi.evaluation.run --name n10000          # تطوير فقط: evaluation_baselines_dev.md و pr_curves_dev.csv (لا يقرأ Test)
uv run python -m takfi.evaluation.forecast_eval --name n10000 --stage select      # ثم validation ثم holdout
uv run python -m takfi.evaluation.latent_diagnostic --name n10000                # تشخيصي فقط
# تجارب الحساسية للقواعد المفترضة
uv run python -m takfi.generator.run --n 1000 --name n1000_nofallback --no-fallback
uv run python -m takfi.generator.run --n 1000 --name n1000_addonsfirst --addons-first
```
