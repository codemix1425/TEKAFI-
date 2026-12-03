# مخطط البيانات (v0)

الكميات MB صحيحة، والأسعار هللة صحيحة.

صنف الاستخدام: **M** مدخل للنموذج (بشرط `record_available_at <= t`) · **T** حقيقة مرجعية، للتقييم فقط · **B** تجاري، لا يدخل نموذج التنبؤ.

| الجدول | الأعمدة | الصنف |
|---|---|---|
| customers | customer_id, subscription_type | M |
| subscriptions | subscription_id, customer_id, plan_id, start_date | M |
| plans / addon_catalog | من `data/catalog/<المشغّل>/` مع `rules.yaml` | M |
| billing_cycles | cycle_id, subscription_id, cycle_start, renewal_date | M |
| usage_records | customer_id, cycle_id, period_start, general_used_mb, social_used_mb, general_balance_mb, social_balance_mb, record_available_at, is_missing | M |
| addon_purchases | customer_id, addon_id, purchased_at, expires_at | M (ما وقع قبل t فقط) |
| alerts | alert_id, customer_id, created_at, type, response, responded_at | M (ما وقع قبل t فقط) |
| simulation_truth | customer_id, period_start, general_demand_mb, social_demand_mb, general_deficit_mb, social_deficit_mb, scenario_type, change_start, change_end, is_permanent | **T** |
| customer_profiles | المستوى، CV، معاملات المولّد | **T** |
| business_assumptions | هامش الإضافة، تكلفة الدعم، احتمالية الشراء | **B** |

قيم الرصيد تكون كما كانت **في نهاية الفترة**. إذا كان `is_missing` صحيحًا فقيم الاستخدام فارغة (وليست صفرًا).

## ممنوع كمدخل
`scenario_type`, `actual_depletion_date`, `planned_change_duration`, `future_usage`, `is_permanent_change`, `purchase_with_alert`, `future_customer_response`، وكل أعمدة الصنف T.

## المخرجات الفعلية للمولّد (v1)
`data/generated/<run>/observed/`: customers, subscriptions, billing_cycles, usage_records, addon_purchases, allowance_grants, allowance_debits.
`data/generated/<run>/truth/`: periods (الرغبة والطلب والعجز والرصيد الحقيقي)، changes (التغيّرات المزروعة ومدتها المخططة)، cycles (العجز وموعده)، profiles، shared_events.

- قيم `usage_records` (الاستخدام والرصيد) لا تُقرأ قبل `record_available_at`.
- `allowance_debits` تحمل `record_available_at` نفس سجلها.
- السجل المفقود: `is_missing=True` والقيم والوقت فارغة. الفترة اللي استخدامها صفر سجلها موجود بقيمة 0.
