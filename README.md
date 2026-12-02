# Masar (مسار) — Live Demo (Streamlit)

Three working modules on real data:

1. **Risk & Impact** — XGBoost trained on OULAD (day-60 early warning, temporal split 2013/2014,
   honest AUC ~0.79 on unseen 2014) + a rule-based academic-impact engine (prerequisite blocking,
   once-a-year courses, final-year flag). Shows top-3 SHAP drivers per student.
2. **Smart Interventions** — suggest -> advisor approve/dismiss -> follow-up delta -> close,
   with a hash-chained audit log. Nothing is applied without an advisor.
3. **AI Academic Advisor (RAG)** — answers only from the real Zagazig University FCI
   credit-hour bylaws (2019 ed., zu.edu.eg), cites the article, refuses out-of-scope questions.

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

First run downloads the embedding model (paraphrase-multilingual-MiniLM-L12-v2 via fastembed/ONNX,
no torch) — takes a minute.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repo.
2. On share.streamlit.io: New app -> pick the repo, branch `main`, main file `streamlit_app.py` -> Deploy.
3. First boot downloads the embedding model (a few minutes). Free tier: 1 GB RAM — this app fits
   (~700 MB peak) because it uses fastembed/ONNX instead of PyTorch.

## Files

- `streamlit_app.py` — the app (3 tabs).
- `risk_model_xgb.pkl` — trained risk model artifact (retrain: `train_model.py build && python train_fit.py`, needs the OULAD zip).
- `masar_advisor.py`, `masar_adapter.py`, `masar_interventions.py`, `impact_engine.py` — delivered Masar modules, unmodified.
- `zu_fci_real_bylaws.json`, `zu_fci_partial_catalogue.json` — real ZU FCI bylaws corpus + partial course catalogue.
- `study_plan.json` — ILLUSTRATIVE demo study plan (OULAD modules AAA–GGG mapped to a made-up 4-year plan); replace with the real department plan for production.
- `test_streamlit.py` — end-to-end test (`python test_streamlit.py`, needs streamlit installed).
