# ICT336 Credit Card Default Risk Assessment (Group 404)

Streamlit web prototype predicting next-month credit card default risk using a tuned Random Forest pipeline (Variant C: categorical repayment history, `SEX` excluded).

## Files
- `app.py` — Streamlit web interface (stateless; no inputs stored)
- `model_pipeline.joblib` — Trained scikit-learn preprocessing + Random Forest pipeline
- `model_info.json` — Final hold-out test metrics, decision threshold, top 3 drivers, and fairness audit
- `requirements.txt` — Exact Python package versions from the Colab training run

## Data & Limitations
Trained on the UCI *Default of Credit Card Clients* dataset (Yeh & Lien, 2009; Taiwan, 2005; CC BY 4.0). Intended strictly for educational demonstration and human credit-officer review, not automated lending decisions.
