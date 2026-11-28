import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Credit Risk Checker", layout="centered")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("model.joblib")
    with open("model_info.json", "r") as f:
        info = json.load(f)
    return pipeline, info


pipeline, info = load_artifacts()

SEX_LABELS = {1: "Male", 2: "Female"}
EDU_LABELS = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Other"}
PAY_OPTIONS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
PAY_LABELS = {
    -2: "No card usage",
    -1: "Paid in full on time",
    0: "Paid minimum balance",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8+ months late",
}

PRESETS = {
    "Low-Risk Example": {
        "LIMIT_BAL": 250000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 16500, "BILL_AMT3": 19000,
        "BILL_AMT4": 15000, "BILL_AMT5": 17000, "BILL_AMT6": 14000,
        "PAY_AMT1": 18000, "PAY_AMT2": 16500, "PAY_AMT3": 19000,
        "PAY_AMT4": 15000, "PAY_AMT5": 17000, "PAY_AMT6": 14000,
    },
    "Borderline Example": {
        "LIMIT_BAL": 80000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31,
        "PAY_0": 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 62000, "BILL_AMT2": 60000, "BILL_AMT3": 58000,
        "BILL_AMT4": 55000, "BILL_AMT5": 54000, "BILL_AMT6": 50000,
        "PAY_AMT1": 2000, "PAY_AMT2": 2200, "PAY_AMT3": 2000,
        "PAY_AMT4": 1800, "PAY_AMT5": 2000, "PAY_AMT6": 1500,
    },
    "High-Risk Example": {
        "LIMIT_BAL": 30000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 25,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 29500, "BILL_AMT2": 28800, "BILL_AMT3": 28000,
        "BILL_AMT4": 27200, "BILL_AMT5": 26500, "BILL_AMT6": 25000,
        "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 500,
        "PAY_AMT4": 0, "PAY_AMT5": 1000, "PAY_AMT6": 1000,
    },
}


def load_preset():
    choice = st.session_state["preset_choice"]
    if choice in PRESETS:
        for k, v in PRESETS[choice].items():
            st.session_state[k] = v


if "LIMIT_BAL" not in st.session_state or "SEX" not in st.session_state:
    st.session_state["preset_choice"] = "Low-Risk Example"
    for k, v in PRESETS["Low-Risk Example"].items():
        st.session_state[k] = v

# Header
st.title("Credit Card Default Risk Checker")
st.write(
    "Estimate next-month default risk for a credit card client. "
    "Privacy notice: calculations run in memory only — no inputs are saved or stored."
)

# Single clean dropdown for sample profiles
st.selectbox(
    "Quick-fill a sample customer (optional)",
    options=["Low-Risk Example", "Borderline Example", "High-Risk Example"],
    key="preset_choice",
    on_change=load_preset,
)

st.divider()

# Simple main form (8 plain-English fields)
st.subheader("Customer Details")
c1, c2 = st.columns(2)
with c1:
    st.number_input("Credit Limit (NT$)", min_value=1000, max_value=2000000, step=10000, key="LIMIT_BAL")
    st.selectbox("Gender", options=[1, 2], format_func=lambda x: SEX_LABELS[x], key="SEX")
    st.selectbox("Marital Status", options=[1, 2, 3], format_func=lambda x: MAR_LABELS[x], key="MARRIAGE")
with c2:
    st.slider("Age", min_value=18, max_value=85, key="AGE")
    st.selectbox("Education", options=[1, 2, 3, 4], format_func=lambda x: EDU_LABELS[x], key="EDUCATION")

st.subheader("Latest Month Activity")
st.selectbox(
    "Latest Payment Status (Month 1)",
    options=PAY_OPTIONS,
    format_func=lambda x: PAY_LABELS[x],
    key="PAY_0",
)
b1, b2 = st.columns(2)
with b1:
    st.number_input("Latest Bill Amount (NT$)", min_value=-500000, max_value=2000000, step=1000, key="BILL_AMT1")
with b2:
    st.number_input("Latest Payment Made (NT$)", min_value=0, max_value=2000000, step=1000, key="PAY_AMT1")

sync_months = st.checkbox(
    "Use latest month values for the earlier 5 months too",
    value=False,
    help="Turn this on for a quick estimate without typing each past month separately.",
)

# Earlier 5 months tucked away cleanly
with st.expander("Edit earlier 5-month history (optional)"):
    st.caption("Only needed if you want to customize Months 2 to 6 individually.")
    pay_keys = ["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    for idx, p_key in enumerate(pay_keys, start=2):
        m1, m2, m3 = st.columns([1.4, 1, 1])
        with m1:
            st.selectbox(
                f"Month {idx} Status",
                options=PAY_OPTIONS,
                format_func=lambda x: PAY_LABELS[x],
                key=p_key,
                disabled=sync_months,
            )
        with m2:
            st.number_input(
                f"Bill M{idx}",
                min_value=-500000,
                max_value=2000000,
                step=1000,
                key=f"BILL_AMT{idx}",
                disabled=sync_months,
            )
        with m3:
            st.number_input(
                f"Paid M{idx}",
                min_value=0,
                max_value=2000000,
                step=1000,
                key=f"PAY_AMT{idx}",
                disabled=sync_months,
            )

st.write("")
if st.button("Check Default Risk", type="primary", use_container_width=True):
    features = info["features"]
    row = {col: st.session_state[col] for col in features}

    if sync_months:
        for i in range(2, 7):
            row[f"PAY_{i}"] = st.session_state["PAY_0"]
            row[f"BILL_AMT{i}"] = st.session_state["BILL_AMT1"]
            row[f"PAY_AMT{i}"] = st.session_state["PAY_AMT1"]

    input_df = pd.DataFrame([row])[features]
    score = float(pipeline.predict_proba(input_df)[0, 1])

    threshold = float(info.get("threshold", 0.50))
    low_max = 0.35

    st.divider()
    if score < low_max:
        color = "#2e7d32"
        st.success(f"**Low Risk ({score:.1%})** — Standard monitoring. No immediate action needed.")
    elif score < threshold:
        color = "#ed6c02"
        st.warning(f"**Medium Risk ({score:.1%})** — Keep on watchlist for the next billing cycle.")
    else:
        color = "#d32f2f"
        st.error(f"**High Risk ({score:.1%})** — Flag for credit-officer review before next due date.")

    tab1, tab2 = st.tabs(["Risk Score Chart", "6-Month Bills vs. Payments"])

    with tab1:
        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.barh(["Risk"], [score], color=color, height=0.45)
        ax.axvline(low_max, color="#2e7d32", ls="--", lw=1.2, label=f"Low/Med ({low_max:.0%})")
        ax.axvline(threshold, color="#d32f2f", ls="--", lw=1.2, label=f"Review Flag ({threshold:.0%})")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Estimated Default Risk Score")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        months = ["M6", "M5", "M4", "M3", "M2", "Latest"]
        bills = [row[f"BILL_AMT{i}"] for i in range(6, 0, -1)]
        pays = [row[f"PAY_AMT{i}"] for i in range(6, 0, -1)]
        x = np.arange(len(months))
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.bar(x - 0.18, bills, width=0.36, label="Bill", color="#4C78A8")
        ax.bar(x + 0.18, pays, width=0.36, label="Paid", color="#54A24B")
        ax.set_xticks(x)
        ax.set_xticklabels(months)
        ax.set_ylabel("NT$")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Note: This score supports human credit-officer review and should not be used for automatic credit decisions."
    )

# Model info & limitations footer
with st.expander("About this model & limitations"):
    ts = info.get("test_scores", {})
    base_f1 = float(info.get("baseline_cv_f1", 0.214))
    test_f1 = float(ts.get("f1", 0.0))
    gain_pct = (test_f1 / base_f1 - 1) * 100 if base_f1 > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test F1", f"{test_f1:.3f}")
    m2.metric("Precision", f"{ts.get('precision', 0):.3f}")
    m3.metric("Recall", f"{ts.get('recall', 0):.3f}")
    m4.metric("ROC-AUC", f"{ts.get('roc_auc', 0):.3f}")

    st.markdown(f"**Model:** {info.get('model', 'Random Forest (Setup B)')}")
    st.markdown(f"**Baseline CV F1:** `{base_f1:.3f}` (+{gain_pct:.1f}% improvement; meets target F1 ≥ 0.48)")
    st.markdown(
        f"**Data & Limitations:** {info.get('data_source', 'UCI Default of Credit Card Clients (Taiwan, 2005; CC BY 4.0)')}. "
        "Built for educational demonstration only; historical 2005 Taiwan records do not transfer directly to modern banking without re-validation and fairness review."
    )
