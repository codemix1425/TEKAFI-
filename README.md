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
