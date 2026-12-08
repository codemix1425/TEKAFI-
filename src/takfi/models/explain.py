"""Why the model says what it says: SHAP values from LightGBM itself (TreeSHAP, pred_contrib),
mapped to short Arabic sentences. No extra dependency."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from takfi.features.model_features import ALL_FEATURES

ARABIC = {
    "hours_left": "الوقت المتبقي على التجديد", "hours_since_cycle_start": "الوقت من بداية الدورة",
    "has_record": "وصول سجل حديث", "seen_periods_1d": "عدد السجلات الواصلة آخر يوم",
    "seen_periods_3d": "عدد السجلات الواصلة آخر 3 أيام", "seen_periods_7d": "عدد السجلات الواصلة آخر أسبوع",
    "pending_periods_1d": "سجلات متأخرة لم تصل", "general_avg_1d_mb": "استهلاك الإنترنت العام آخر يوم",
    "general_avg_3d_mb": "استهلاك الإنترنت العام آخر 3 أيام", "general_avg_7d_mb": "استهلاك الإنترنت العام آخر أسبوع",
    "social_avg_1d_mb": "استهلاك السوشيال آخر يوم", "social_avg_3d_mb": "استهلاك السوشيال آخر 3 أيام",
    "social_avg_7d_mb": "استهلاك السوشيال آخر أسبوع", "social_unlimited": "السوشيال غير محدود",
    "operator_code": "المشغّل", "cycle_days": "طول الدورة",
    "ratio_1d_7d": "استهلاك اليوم مقارنة بالأسبوع", "ratio_3d_prev11d": "آخر 3 أيام مقارنة بما قبلها",
    "cusum_up_3d": "مؤشر ارتفاع مفاجئ (CUSUM)", "cusum_down_3d": "مؤشر انخفاض مفاجئ (CUSUM)",
    "cusum_up_7d": "مؤشر ارتفاع خلال أسبوع (CUSUM)", "social_share_shift": "تحوّل الاستهلاك بين العام والسوشيال",
    "hour_of_day": "ساعة اليوم", "day_of_week": "يوم الأسبوع", "weekend_share_left": "أيام الويكند المتبقية",
    "in_event_now": "مناسبة حالية (مثل رمضان)", "event_share_left": "مناسبات قبل التجديد",
    "shared_event_ahead": "حدث عام قادم (مثل مباراة)", "customer_weekend_ratio": "عادتك في الويكند",
    "general_avg_14d_mb": "معدل الإنترنت العام آخر أسبوعين", "social_avg_14d_mb": "معدل السوشيال آخر أسبوعين",
    "general_avg_28d_mb": "معدل الإنترنت العام آخر 4 أسابيع", "social_avg_28d_mb": "معدل السوشيال آخر 4 أسابيع",
    "daily_cv_14d": "تذبذب استهلاكك اليومي", "prev_used_share_general": "استهلاكك في الدورة السابقة",
    "prev_exhausted": "نفاد الباقة في الدورة السابقة", "cycles_seen": "عدد الدورات السابقة",
    "tenure_days": "مدة الاشتراك", "general_balance_est_mb": "رصيد الإنترنت العام المتبقي",
    "social_balance_est_mb": "رصيد السوشيال المتبقي", "general_granted_mb": "حجم الباقة والإضافات (عام)",
    "social_granted_mb": "حجم الباقة والإضافات (سوشيال)", "general_left_share": "نسبة المتبقي من العام",
    "social_left_share": "نسبة المتبقي من السوشيال", "proj_3d": "هل يكفي الرصيد بمعدل آخر 3 أيام",
    "proj_7d": "هل يكفي الرصيد بمعدل آخر أسبوع",
}
assert set(ARABIC) == set(ALL_FEATURES), set(ALL_FEATURES) ^ set(ARABIC)


def shap_values(model: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Contribution of each feature to the log-odds; the last column (bias) is dropped."""
    contrib = model.predict(X[ALL_FEATURES], pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=ALL_FEATURES, index=X.index)


def top_reasons(model: lgb.Booster, row: pd.DataFrame, k: int = 3) -> list[dict]:
    """The k features that push the risk up the most, in Arabic, for one snapshot."""
    s = shap_values(model, row).iloc[0].sort_values(ascending=False)
    return [{"feature": f, "text": ARABIC[f], "value": float(row[f].iloc[0]), "push": float(v)}
            for f, v in s.head(k).items() if v > 0]


def global_importance(model: lgb.Booster, X: pd.DataFrame) -> pd.Series:
    return shap_values(model, X).abs().mean().sort_values(ascending=False)


def load_classifier(model_dir: Path) -> lgb.Booster:
    return lgb.Booster(model_file=str(model_dir / "classifier.txt"))
