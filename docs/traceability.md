# مصفوفة تتبّع المتطلبات (Requirements Traceability Matrix)

> ربط المعايير الـ64 في [takfi-project-context.md](../takfi-project-context.md) بالكود والاختبارات. الحالة مبنية على **تشغيل الاختبارات وقراءة الكود** (آخر تحديث 2026-12-03 بعد المرحلة 4أ)، لا على علامات PLAN.md.
>
> ✅ منجز ومختبر · 🟡 جزئي · ⬜ مخطط · ➖ خارج النطاق بقرار
>
> الاختصارات: `gen/` = `src/takfi/generator/`، `eng` = `src/takfi/engine/allowance.py`، `val` = `src/takfi/validation/`، `T:` = ملف اختبار في `tests/`.

## الباقة والقواعد (1–7)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 1 | دورة التجديد | `eng` `start_cycle`، `plans.csv: cycle_days` | T:engine case6، T:generator size | ✅ |
| 2 | تنوع الباقات | كتالوج 68 باقة، `generator.yaml: plan_pool` (20) | T:catalog | ✅ |
| 3 | توزيع عام/سوشيال | `gen/demand.py`، `gen/profiles.py` | T:engine case1 | ✅ |
| 4 | قواعد الـfallback | `eng` `_draw`، `rules.yaml` | T:engine case2–4، T:generator fallback_used | ✅ منفّذ، القاعدة نفسها **مفترضة** ([rules_verification](rules_verification.md)) |
| 5 | الإضافات | `eng` `add_addon`، `gen/simulate.py` | T:generator addons_bought | ✅ |
| 6 | الصلاحية | `eng` `expires_at` | T:engine case5، T:generator addons_expire | ✅ |
| 7 | الطلب مقابل الفعلي | `truth/` مقابل `observed/` | T:generator no_truth_columns | ✅ |

## سلوك العميل (8–19)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 8 | مستوى الاستخدام | `profiles.py: pace` | report.md | ✅ |
| 9 | التذبذب الطبيعي | `demand.py: daily_noise` | report.md (CV المحقق) | ✅ |
| 10 | تفاوت الانتظام | 4 مستويات CV | report.md | ✅ |
| 11 | أسبوعية | `weekend_lift` | فحص بصري | ✅ |
| 12 | يومية | Dirichlet على 4 فترات | فحص بصري | ✅ |
| 13 | داخل الدورة | `cycle_start_boost` | — | ✅ (بدون اختبار مخصص) |
| 14 | الاستمرارية (AR) | `lognormal_ar1`، `markov_regime` | report.md: lag-1 الصافي يتبع ar_phi (0.24 → 0.73) | ✅ (القياس القديم كان يخلطه بالأصفار والنمط الأسبوعي) |
| 15 | ترابط الحصص | `cross_corr` | report.md | ✅ |
| 16 | عدم التجانس | 3 عائلات تذبذب × 4 CV × pace | report.md | ✅ |
| 17 | سلوك مرتبط بالرصيد | `rationing` في `simulate.py` | — | ✅ |
| 18 | عدة دورات | 3 دورات | T:generator size | ✅ |
| 19 | الاستجابة للتنبيهات | — | — | ⬜ المرحلة 9 (اختيارية) |

## سيناريوهات التغيّر (20–31)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 20 | مفاجئ | `changes.py` | T:generator scenarios_present | ✅ |
| 21 | مؤقت | `temporary_spike` | نفسه | ✅ |
| 22 | مستمر | `persistent_increase` | نفسه | ✅ |
| 23 | تدريجي | `gradual_increase` | نفسه | ✅ |
| 24 | الحجم | `magnitude` | `truth/` | ✅ |
| 25 | المدة | `duration_days` | `truth/` | ✅ |
| 26 | التوقيت | `change_window_days` | `truth/` | ✅ |
| 27 | تغييرات متعددة | `multiple_changes` | نفسه | ✅ |
| 28 | الحصة المتأثرة | `target_probs` | `truth/` | ✅ |
| 29 | هيكلي | `permanent_prob` | — | ✅ |
| 30 | أحداث مشتركة | `shared_events` | فحص بصري | ✅ |
| 31 | عدم اليقين | `permanent_prob` + مؤقت مقابل مستمر | T:generator increase_with_and_without_deficit | ✅ |

## الخصائص الإحصائية (32–36)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 32 | التوزيع | Gamma وLog-normal | report.md | ✅ |
| 33 | توازن النفاد | ~29% دورات عجز | T:generator outcome_balance | ✅ |
| 34 | التداخل | تغيّر ثانوي 25%، `high_stable` | T:generator scenarios_overlap، report.md: AUC مؤشر القفزة 0.64–0.74 (n1000) | ✅ |
| 35 | القيم المتطرفة | `outlier_prob` | — | ✅ |
| 36 | تنوع آليات التوليد | 3 عائلات | report.md | ✅ |

## جودة البيانات (37–43)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 37 | الصفر | `zero_prob`، `zero_days` | T:generator zero_is_not_missing | ✅ |
| 38 | المفقود | `observation.py` | نفسه | ✅ |
| 39 | التأخير | `record_available_at` | T:generator late_records، T:snapshots twin | ✅ |
| 40 | Cold start | `new_customer` في المولّد | — | 🟡 البيانات موجودة؛ **التقييم** حسب عمر العميل مخطط (المرحلة 5) |
| 41 | الحالات الحدية | المحرك + الـlabels + المقاييس | T:engine، T:boundaries (8) | ✅ |
| 42 | اختلاف التجديد | `start_jitter_days` | — | ✅ |
| 43 | مرتفع دون نفاد | `high_stable` | T:generator heavy_by_nature | ✅ |

## المنهجية (44–56)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 44 | إعادة الإنتاج | SeedSequence | T:generator reproducible_seed_42 | ✅ |
| 45 | التخصيص | YAML + Pydantic | `load_config` | ✅ |
| 46 | سلامة البيانات | `val/checks.py` | T:generator integrity | ✅ |
| 47 | الاتساق الزمني | `time_grid` check | نفسه | ✅ |
| 48 | الحقيقة المرجعية | `truth/`، الهدف المرصود في `labels.py` | `label_audit.py`، T:snapshots exhaustion_label | ✅ |
| 49 | منع التسرب | snapshots من `observed/` فقط، `evaluation/splits.py` (عملاء + تاريخ فعلي) | T:snapshots twin + no_truth، T:splits (5) | ✅ |
| 50 | التعميم | — | — | ⬜ سيناريو مخفي وباقات غير مرئية (المرحلة 5أ) |
| 51 | التحقق الإحصائي | `val/report.py` | report.md: CV، lag-1، الترابط، نسبة العجز، التداخل | ✅ |
| 52 | الحساسية | `--no-fallback`، `--addons-first` | [rules_verification.md](rules_verification.md) | 🟡 القواعد المفترضة منجزة؛ حساسية معاملات المولّد في المرحلة 10 |
| 53 | الضغط | — | — | ⬜ المرحلة 10 |
| 54 | التحقق اليدوي | صفحة Streamlit | — | 🟡 الصفحة جاهزة؛ **مراجعة الفريق** لم تتم |
| 55 | استقلال المولّد | الميزات لا تقرأ معاملات المولّد | T:snapshots no_truth | 🟡 مضمون للميزات؛ اختبار «النموذج على عائلة تذبذب لم يتدرب عليها» مخطط |
| 56 | توثيق الافتراضات | `docs/assumptions.md` | — | ✅ |

## إضافات (57–64)
| # | المعيار | التنفيذ | الدليل | الحالة |
|---|---|---|---|---|
| 57 | سنوية | رمضان والعيد؛ الصيف والدراسة في تشغيل منفصل | run `summer` | ✅ |
| 58 | تغير الروتين | `night_shift` في الأحداث | — | 🟡 مرتبط بالأحداث فقط، لا يوجد تحوّل روتين دائم مستقل |
| 59 | Prepaid/Postpaid | مسبق الدفع فقط | — | ➖ قرار (A9) |
| 60 | رسوم التجاوز | التعرفة مسجلة في `rules.yaml` | — | 🟡 غير مستخدمة (A8) |
| 61 | احتمال التواصل مع الدعم | — | — | ⬜ المرحلة 9أ (محاكي الأثر) كافتراض |
| 62 | تكلفة الدعم | — | — | ⬜ نفسه |
| 63 | هامش ربح الإضافات | — | — | ⬜ نفسه |
| 64 | الشراء بدون توصية | `choose_addon` في `simulate.py` | T:generator addons_bought | ✅ |

## الملخص
- ✅ 51 · 🟡 6 · ⬜ 6 · ➖ 1 = 64.
- نحدّث هذا الملف مع كل مرحلة.
