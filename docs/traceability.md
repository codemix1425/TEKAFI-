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
| 49 | منع التسرب | snapshots من `observed/` فقط، `evaluation/splits.py` (عملاء + تاريخ فعلي)، ملف تطوير بدون عملاء Test، `load_dev_run`، قفل `--final` | T:snapshots twin + no_truth، T:splits (5)، T:p0 isolation + freeze | ✅ (مع إفصاح P0 عن اطلاع تاريخي على نتائج الطرق المرجعية في Test) |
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

## مراجعة Codex (P0، 2026-12-04)
كل ملاحظة تحققنا منها بالكود. التفاصيل والأرقام في تقرير P0.

| الملاحظة | التصنيف | الإصلاح | الدليل |
|---|---|---|---|
| `evaluation/run.py` يقرأ Test | صحيحة | للتطوير فقط، والمخرجات القديمة معزولة | `_quarantine_test_outputs/` |
| رصيد إضافة منتهية في الـsnapshot | صحيحة، وأثرها صغير جدًا (0.13% من الصفوف) | `_expired_left` | T:p0 snapshot_removes… |
| `wallet_at` والفترات المعلّقة | صحيحة | `since` وسحب حسب وقت اليوم | T:p0 add_on_that_served…، non_contiguous… |
| صفوف عملاء Test في ملف التطوير | صحيحة (334,668 صفًا) | `DEV_ROLES` و`load_dev_run` | T:p0 dev_run_loader…، T:models development_table… |
| سلامة التجميد | صحيحة جزئيًا: عدم وجود `frozen.json` لـn10000 ليس خطأ لأنه لم يُجمَّد أصلًا | بصمة Test، وعتبات مجمّدة، و`final_lock` | T:p0 check_frozen_* (5) |
| السوشيال الصفري حدث | صحيحة في المنطق، بلا أثر حالي (0 دورة متأثرة في n1000_nofallback) | الحصة من المنح | T:p0 zero_social… |
| F1 الهجين وتسمية `deficit_cycles` | صحيحة | `f1_24h` و`event_cycles` | T:p0 cycle_metrics_by_hand |
| الحد اليومي يتجاهل الصلاحية | صحيحة | المحرك مع bisection | T:p0 daily_budget… |
| ترتيب التوصية الجزئية | صحيحة | أقل عجز، ثم التغطية، ثم السعر | T:p0 partial_recommendation… |
| مرجع الطلب الثابت (Critical) | صحيحة | `behavioral_replay` | T:p0 behavioral_replay… (2) |
| الأهلية بمعرفة لاحقة | صحيحة، وأثرها صغير (494 صفًا من 172,297) | `eligible_at_t` و`target_at_t` | T:p0 label_eligibility… |
| تعريف «مراقَب» في التشخيص واسع | صحيحة | التقسيم إلى ثلاث حالات | `latent_diagnostic.json` |
| نضج الملصقات (401 سجل) | صحيحة | أُصلح في P1 (`label_maturity`) | T:p1 label_maturity… |
| الترجيح وفترات الثقة | ملاحظة صحيحة | مؤجل | — |
| (اكتشفناه أثناء P0) إعادة حساب التقسيم على عملاء التطوير وحدهم تنقل عملاء بين المجموعات | خطأ مؤكد في تعديلنا، أوقفه الـassert قبل أي مخرج | `split_groups` يقرأ `split_manifest` | T:p0 groups_are_never_recomputed…، split_groups_reads… |

**إفصاح:** مسار `evaluation.run` القديم حسب نتائج الطرق المرجعية على Test لـn10000 بتاريخ 2026-12-03، واستُخدمت في PLAN (المرحلة 4أ). وشُغّل `--final` مرة على تشغيل `default` التجريبي (100 عميل)، لا على n10000. لم تُختر عتبة النموذج ولا ميزاته ولا إعداداته من أي منها.

## P1 (2026-12-04)
| البند | التنفيذ | الدليل |
|---|---|---|
| نضج الملصقات | `label_maturity` (249 دورة غير ناضجة تُستبعد) | T:p1 label_maturity_at_the_cutoff |
| سجل قديم يصل بعد الأحدث | توزيع الاستهلاك غير المرئي بترتيب المحرك على المنح الصالحة وقتها | T:p1 late_older_record…، unseen_usage… |
| خصائص P1 متاحة عند t | 27 خاصية في 6 مجموعات | T:p1 p1_features_are_identical_for_twins…، feature_values… |
| فصل الاختيار عن المعايرة عن التأكيد | `p1_roles` و`selection.json` قبل confirm | T:p1 p1_roles… |
| A محفوظة | `p1/A_reference.json` | `a_reference` في كل خطوة |

## P2 (2026-12-04)
| البند | التنفيذ | الدليل |
|---|---|---|
| معايير القبول قبل النتائج | `configs/p2.yaml` + `p2/criteria_lock.json` (sha256 d825c65a…) | الطابع الزمني قبل أول تدريب |
| الاستهلاك المفقود ليس صفرًا | النافذة missing = NaN، والتدريب على ok فقط، وأثر ذلك مقيس مقابل الطلب الخفي | T:p2 lost_record_is_missing_not_zero، late_record_missing_only_for_fit_roles |
| الرقابة لكل أفق | status ok/censored/missing لكل نوع وأفق | T:p2 censored_when_balance_reaches_zero؛ `censoring_full_validation` في eval.json |
| لا أفق بعد التجديد، ورتابة الاحتمال | `monotone_cdf`، و`h_eff = min(h, hours_left)` | T:p2 monotone_cdf، window_capped_at_renewal…، stack_caps_horizon |
| Hazard صحيح | `person_periods` و`hazard_cdf` | T:p2 person_periods، hazard_cdf_survival |
| المحاكاة الهجينة بلا جمع Quantiles مستقلة | إعادة تحجيم بالرتبة تحفظ الشكل والاقتران | T:p2 rank_targets_and_rescale_keep_order_and_pairing |
| حالات النفاد المتوقع لها «لا نفاد» تبقى في المقاييس | خطؤها = الوقت المتبقي، ونسبتها منشورة | T:p2 truth_keeps_exhausting_cases_predicted_as_none |
| المرجع على العينة نفسها | Monte Carlo يُعاد بالبذور نفسها ويطابق المخزّن | `p2/mc_info.json` |
| Intent والطلب الخفي ليسا خاصية ولا هدفًا قابلًا للنشر | latent مفصول ومعلَّم «تشخيص فقط» | `p2_eval.py` |

## P2.1 (2026-12-04)
| البند | التنفيذ | الدليل |
|---|---|---|
| معايير قبل النتائج | `configs/p21.yaml` + `p21/criteria_lock.json` (a95a6dee…) | T:p21 p21_criteria_locked_before_results |
| اتفاق النفاد بنيوي ومقامه | `p21_verify.py` | `p21/verify.json` |
| المخدوم ليس الطلب | الفترة المراقَبة تُعوَّض بقيمة ≥ المخدوم، والدقيقة تبقى | T:p21 exact_periods_untouched_and_censored_at_least_served |
| الرقابة غير الفقد | آليتان وعلَمان منفصلان، وفحص MCAR | T:p21 lost_is_a_separate_unconditional_draw؛ `imputation_info.json` |
| لا مستقبل ولا طلب خفي في التدريب | متبرعون من الماضي فقط، وفحص المصدر | T:p21 donors_only_from_the_past…، no_hidden_demand_in_operational_path |
| النوافذ والتأخر بعد الفصل | `imputed_windows` | T:p21 imputed_windows_missing_and_late |
| اعتماد العام/السوشيال والزمني في الهجين | `dependence` + فحص المعايرة المشتركة | T:p21 rescale_keeps_rank_dependence_and_path_shape؛ `B_dependence` |

## الملخص
- ✅ 51 · 🟡 6 · ⬜ 6 · ➖ 1 = 64.
- نحدّث هذا الملف مع كل مرحلة.
