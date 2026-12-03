# تكفي؟ | Will It Last?

الخطة والتقدم في [PLAN.md](PLAN.md).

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
uv run python -m takfi.evaluation.run --name n10000          # evaluation.md و pr_curves.csv
# تجارب الحساسية للقواعد المفترضة
uv run python -m takfi.generator.run --n 1000 --name n1000_nofallback --no-fallback
uv run python -m takfi.generator.run --n 1000 --name n1000_addonsfirst --addons-first
```
