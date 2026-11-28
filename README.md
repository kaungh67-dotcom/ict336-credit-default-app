import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Credit Card Default Risk Checker", layout="wide")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("model_pipeline.joblib")
    with open("model_info.json", "r") as f:
        info = json.load(f)
    return pipeline, info


pipeline, info = load_artifacts()

EDU_LABELS = {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Others"}
PAY_OPTIONS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
PAY_LABELS = {
    -2: "-2 · No consumption",
    -1: "-1 · Paid in full on time",
    0: "0 · Paid minimum / revolving",
    1: "1 · 1 month late",
    2: "2 · 2 months late",
    3: "3 · 3 months late",
    4: "4 · 4 months late",
    5: "5 · 5 months late",
    6: "6 · 6 months late",
    7: "7 · 7 months late",
    8: "8 · 8+ months late",
}

PRESETS = {
    "low": {
        "LIMIT_BAL": 250000, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 16500, "BILL_AMT3": 19000,
        "BILL_AMT4": 15000, "BILL_AMT5": 17000, "BILL_AMT6": 14000,
        "PAY_AMT1": 18000, "PAY_AMT2": 16500, "PAY_AMT3": 19000,
        "PAY_AMT4": 15000, "PAY_AMT5": 17000, "PAY_AMT6": 14000,
    },
    "medium": {
        "LIMIT_BAL": 80000, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31,
        "PAY_0": 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 62000, "BILL_AMT2": 60000, "BILL_AMT3": 58000,
        "BILL_AMT4": 55000, "BILL_AMT5": 54000, "BILL_AMT6": 50000,
        "PAY_AMT1": 2000, "PAY_AMT2": 2200, "PAY_AMT3": 2000,
        "PAY_AMT4": 1800, "PAY_AMT5": 2000, "PAY_AMT6": 1500,
    },
    "high": {
        "LIMIT_BAL": 30000, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 25,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 29500, "BILL_AMT2": 28800, "BILL_AMT3": 28000,
        "BILL_AMT4": 27200, "BILL_AMT5": 26500, "BILL_AMT6": 25000,
        "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 500,
        "PAY_AMT4": 0, "PAY_AMT5": 1000, "PAY_AMT6": 1000,
    },
}

if "LIMIT_BAL" not in st.session_state:
    for k, v in PRESETS["low"].items():
        st.session_state[k] = v


def apply_preset(key):
    for k, v in PRESETS[key].items():
        st.session_state[k] = v


# Header
st.title("Credit Card Default Risk Assessment")
st.caption(
    "ICT336 Group 404 · Decision-support prototype for bank credit officers. "
    "Privacy notice: calculations run in memory only — no user inputs are saved or logged."
)

# Quick-fill presets for live demos
st.markdown("**Quick-fill synthetic demo profiles:**")
p1, p2, p3 = st.columns(3)
p1.button("Load Low-Risk Profile", on_click=apply_preset, args=("low",), use_container_width=True)
p2.button("Load Borderline Profile", on_click=apply_preset, args=("medium",), use_container_width=True)
p3.button("Load High-Risk Profile", on_click=apply_preset, args=("high",), use_container_width=True)

st.divider()

# Section 1: Customer Profile (SEX excluded per Variant C for data minimisation)
st.subheader("1. Customer Profile")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.number_input("Credit Limit (NT$)", min_value=1000, max_value=2000000, step=10000, key="LIMIT_BAL")
with c2:
    st.number_input("Age (years)", min_value=18, max_value=100, step=1, key="AGE")
with c3:
    st.selectbox("Education", options=[1, 2, 3, 4], format_func=lambda x: EDU_LABELS[x], key="EDUCATION")
with c4:
    st.selectbox("Marital Status", options=[1, 2, 3], format_func=lambda x: MAR_LABELS[x], key="MARRIAGE")

# Section 2: 6-Month Repayment Status
st.subheader("2. Repayment Status (Last 6 Months)")
pay_keys = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
pay_titles = ["Month 1 (Latest)", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6 (Oldest)"]
r1 = st.columns(3)
r2 = st.columns(3)
for idx, (col_ui, p_key, title) in enumerate(zip(r1 + r2, pay_keys, pay_titles)):
    with col_ui:
        st.selectbox(title, options=PAY_OPTIONS, format_func=lambda x: PAY_LABELS[x], key=p_key)

# Section 3: 6-Month Bills & Payments
st.subheader("3. Monthly Bill Statements & Payments (NT$)")
b_cols = st.columns(6)
for i in range(1, 7):
    with b_cols[i - 1]:
        st.number_input(f"Bill M{i}", min_value=-500000, max_value=2000000, step=1000, key=f"BILL_AMT{i}")
        st.number_input(f"Paid M{i}", min_value=0, max_value=2000000, step=1000, key=f"PAY_AMT{i}")

st.divider()

# Predict button
if st.button("Predict Next-Month Default Risk", type="primary", use_container_width=True):
    features = info["features"]
    input_df = pd.DataFrame([{col: st.session_state[col] for col in features}])[features]
    score = float(pipeline.predict_proba(input_df)[0, 1])

    threshold = float(info.get("decision_threshold", 0.5))
    low_max = min(float(info.get("risk_bands", {}).get("low_max", 0.35)), threshold - 0.05)

    if score < low_max:
        band, color, action = "LOW RISK", "#2e7d32", "Standard monitoring — no immediate action required."
    elif score < threshold:
        band, color, action = "MEDIUM RISK", "#ed6c02", "Watchlist — monitor next statement cycle."
    else:
        band, color, action = "HIGH RISK", "#d32f2f", "Flag for human credit-officer review / credit-limit check."

    # Result Banner
    res_left, res_right = st.columns([1, 2])
    with res_left:
        st.metric("Estimated Default Risk Score", f"{score:.1%}")
        st.markdown(f"<h3 style='color:{color}; margin-top:0;'>{band}</h3>", unsafe_allow_html=True)
        st.write(action)
        st.caption(
            f"Decision threshold: {threshold:.0%}. Because balanced class weights were used during training, "
            "treat this as a relative risk score supporting human review, not an automatic credit decision."
        )

    with res_right:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))

        # Chart 1: Risk Score Gauge Bar
        ax1.barh(["Risk Score"], [score], color=color, height=0.4)
        ax1.axvline(low_max, color="#2e7d32", ls="--", lw=1.2, label=f"Low/Med ({low_max:.0%})")
        ax1.axvline(threshold, color="#d32f2f", ls="--", lw=1.2, label=f"Flag ({threshold:.0%})")
        ax1.set_xlim(0, 1)
        ax1.set_xlabel("Model Risk Score")
        ax1.set_title("Customer Risk vs. Thresholds")
        ax1.legend(loc="lower right", fontsize=8)

        # Chart 2: 6-Month Bill vs Payment
        months = ["M6", "M5", "M4", "M3", "M2", "M1 (Now)"]
        bills = [st.session_state[f"BILL_AMT{i}"] for i in range(6, 0, -1)]
        pays = [st.session_state[f"PAY_AMT{i}"] for i in range(6, 0, -1)]
        x = np.arange(len(months))
        ax2.bar(x - 0.18, bills, width=0.36, label="Bill", color="#4C78A8")
        ax2.bar(x + 0.18, pays, width=0.36, label="Paid", color="#54A24B")
        ax2.set_xticks(x)
        ax2.set_xticklabels(months, fontsize=8)
        ax2.set_ylabel("NT$")
        ax2.set_title("6-Month Bills vs. Payments")
        ax2.legend(fontsize=8)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# Model Summary & Limitations Footer
with st.expander("Model Performance, Top Drivers & Limitations"):
    tm = info.get("test_metrics", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Test F1", f"{tm.get('f1', 0):.3f}")
    m2.metric("Dummy Baseline F1", f"{tm.get('dummy_f1', 0):.3f}")
    m3.metric("Gain vs. Baseline", f"+{tm.get('relative_gain_pct', 0):.1f}%")
    m4.metric("Test ROC-AUC", f"{tm.get('roc_auc', 0):.3f}")

    st.markdown(f"**Model:** {info.get('model_name', 'Random Forest')}")
    drivers = info.get("top_3_drivers", [])
    if drivers:
        driver_text = ", ".join([f"`{d['feature']}` ({d['importance']:.4f})" for d in drivers])
        st.markdown(f"**Top 3 Default Drivers (Permutation Importance):** {driver_text}")

    st.markdown(
        "**Limitations & Ethics:** Trained on 30,000 clients from a single Taiwanese bank in 2005 "
        "(UCI Machine Learning Repository, CC BY 4.0). `SEX` is excluded from model inputs for data minimisation, "
        "though proxy effects remain possible. Do not use on modern or non-Taiwanese portfolios without re-validation."
    )
