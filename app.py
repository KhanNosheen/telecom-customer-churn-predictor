import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telecom Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# CatBoost (Balanced) evaluation metrics
MODEL_METRICS = {
    "Test ROC-AUC": 0.9822,
    "Churn F1-Score": 0.8264,
    "Churn Precision": 0.7576,
    "Churn Recall": 0.9091,
}

MODEL_PATH = "./models/churn_pipeline.pkl"

TEAL_ACCENT = "#5f9ea0"
TEAL_BRIGHT = "#8bd3d6"
TEAL_DARK_BG = "#132a2e"
TEAL_HOVER_BG = "#1c3d42"

st.markdown(
    f"""
    <style>
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }}

        /* Prominent hero header + project overview */
        .hero-box {{
            background: linear-gradient(135deg, #161b22 0%, {TEAL_DARK_BG} 100%);
            border: 1px solid #2b3440;
            border-radius: 14px;
            padding: 22px 26px;
            margin-bottom: 22px;
        }}
        .hero-title {{
            font-size: 2.1rem;
            font-weight: 700;
            line-height: 1.2;
            color: #f0f6fc;
            margin: 0 0 8px 0;
            letter-spacing: -0.02em;
        }}
        .hero-subtitle {{
            font-size: 0.98rem;
            line-height: 1.55;
            color: #c9d6df;
            margin: 0;
        }}

        /* Tabs with cohesive teal active text and indicator line */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid #2b3440;
            padding-bottom: 4px;
            margin-bottom: 16px;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 40px;
            background-color: transparent !important;
            color: #9ba7b4 !important;
            border: none !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 0 16px !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background-color: {TEAL_HOVER_BG} !important;
            color: {TEAL_BRIGHT} !important;
        }}
        .stTabs [data-baseweb="tab"][aria-selected="true"],
        .stTabs [data-baseweb="tab"][aria-selected="true"] p {{
            color: {TEAL_BRIGHT} !important;
        }}
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            background-color: {TEAL_DARK_BG} !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            background-color: {TEAL_ACCENT} !important;
            height: 3px !important;
        }}

        /* Primary button styled in cohesive teal */
        div.stButton > button[kind="primary"] {{
            background-color: {TEAL_DARK_BG};
            border: 1px solid {TEAL_ACCENT};
            color: {TEAL_BRIGHT};
            font-weight: 600;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            margin-top: 12px;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: {TEAL_HOVER_BG};
            border-color: {TEAL_BRIGHT};
            color: #e6ffff;
        }}

        /* Teal status & prompt boxes */
        .teal-info-box {{
            background-color: {TEAL_DARK_BG};
            border: 1px solid {TEAL_ACCENT};
            color: {TEAL_BRIGHT};
            padding: 12px 16px;
            border-radius: 10px;
            margin-bottom: 12px;
        }}
        .high-risk-box {{
            background-color: #1a2b34;
            border: 1px solid {TEAL_BRIGHT};
            color: #d8f6f7;
            padding: 12px 16px;
            border-radius: 10px;
            font-weight: 600;
            margin-bottom: 12px;
        }}
        .low-risk-box {{
            background-color: {TEAL_DARK_BG};
            border: 1px solid {TEAL_ACCENT};
            color: {TEAL_BRIGHT};
            padding: 12px 16px;
            border-radius: 10px;
            font-weight: 600;
            margin-bottom: 12px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">Telecom Customer Churn Predictor</div>
        <p class="hero-subtitle">
            Interactive customer risk scoring powered by CatBoost. Adjust customer attributes across tabs and run predictions to identify subscribers at risk of leaving. This application evaluates account profile, usage activities, and service value to support proactive retention decisions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline(path: str = MODEL_PATH):
    return joblib.load(path)


try:
    pipeline = load_pipeline()
except FileNotFoundError:
    st.error(f"`{MODEL_PATH}` was not found in the project folder.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load `{MODEL_PATH}`: {exc}")
    st.stop()

DEFAULTS = {
    "age": 35,
    "subscription_length": 24,
    "charge_amount": 1,
    "age_group": 2,
    "tariff_plan": 1,
    "status": 1,
    "seconds_of_use": 4500,
    "frequency_of_use": 60,
    "frequency_of_sms": 15,
    "distinct_called_numbers": 20,
    "complains": 0,
    "call_failure": 3,
    "customer_value": 500.0,
    "has_prediction": False,
    "last_pred": None,
    "last_proba": None,
    "last_input_df": None,
}

for key, default_val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    tab1, tab2, tab3 = st.tabs(
        ["Account and Profile", "Usage and Activities", "Service and Value"]
    )

    with tab1:
        st.caption("Customer demographics, plan type, and account status")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.number_input("Age", min_value=10, max_value=100, step=1, key="age")
            st.number_input(
                "Subscription Length (Months)",
                min_value=0,
                max_value=120,
                step=1,
                key="subscription_length",
            )
            st.number_input(
                "Charge Amount", min_value=0, max_value=100, step=1, key="charge_amount"
            )
        with c2:
            st.selectbox("Age Group", options=[1, 2, 3, 4, 5], key="age_group")
            st.selectbox("Tariff Plan", options=[1, 2], key="tariff_plan")
            st.selectbox("Status", options=[1, 2], key="status")

    with tab2:
        st.caption("Call duration, call/SMS frequency, and unique contacts")
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            st.number_input(
                "Seconds of Use", min_value=0, max_value=500000, step=100, key="seconds_of_use"
            )
            st.number_input(
                "Frequency of Use", min_value=0, max_value=500, step=1, key="frequency_of_use"
            )
        with c4:
            st.number_input(
                "Frequency of SMS", min_value=0, max_value=1000, step=1, key="frequency_of_sms"
            )
            st.number_input(
                "Distinct Called Numbers",
                min_value=0,
                max_value=200,
                step=1,
                key="distinct_called_numbers",
            )

    with tab3:
        st.caption("Service issues, complaints, and overall customer value")
        c5, c6 = st.columns(2, gap="medium")
        with c5:
            st.selectbox("Complains (0 = No, 1 = Yes)", options=[0, 1], key="complains")
            st.number_input(
                "Call Failure", min_value=0, max_value=100, step=1, key="call_failure"
            )
        with c6:
            st.number_input(
                "Customer Value",
                min_value=0.0,
                max_value=10000.0,
                step=10.0,
                key="customer_value",
            )

    predict_clicked = st.button("Predict Churn Risk", type="primary", use_container_width=True)

current_input_df = pd.DataFrame(
    [
        {
            "Call Failure": st.session_state["call_failure"],
            "Complains": st.session_state["complains"],
            "Subscription Length": st.session_state["subscription_length"],
            "Charge Amount": st.session_state["charge_amount"],
            "Seconds of Use": st.session_state["seconds_of_use"],
            "Frequency of use": st.session_state["frequency_of_use"],
            "Frequency of SMS": st.session_state["frequency_of_sms"],
            "Distinct Called Numbers": st.session_state["distinct_called_numbers"],
            "Age Group": st.session_state["age_group"],
            "Tariff Plan": st.session_state["tariff_plan"],
            "Status": st.session_state["status"],
            "Age": st.session_state["age"],
            "Customer Value": st.session_state["customer_value"],
        }
    ]
)

if predict_clicked:
    try:
        pred = int(pipeline.predict(current_input_df)[0])
        proba = (
            float(pipeline.predict_proba(current_input_df)[0][1])
            if hasattr(pipeline, "predict_proba")
            else None
        )
        st.session_state["has_prediction"] = True
        st.session_state["last_pred"] = pred
        st.session_state["last_proba"] = proba
        st.session_state["last_input_df"] = current_input_df.copy()
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with right_col:
    st.markdown("### Prediction Output")

    if st.session_state["has_prediction"]:
        proba = st.session_state["last_proba"]
        pred = st.session_state["last_pred"]
        shown_df = st.session_state["last_input_df"]

        if proba is not None:
            st.metric("Churn Probability", f"{proba:.1%}")
            st.progress(min(max(proba, 0.0), 1.0))

        if pred == 1:
            st.markdown(
                '<div class="high-risk-box">High Churn Risk — Customer shows elevated likelihood of churning.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="low-risk-box">Low Churn Risk — Customer is likely to stay.</div>',
                unsafe_allow_html=True,
            )

        with st.expander("View Model Input Row"):
            st.dataframe(shown_df, use_container_width=True)
    else:
        st.markdown(
            '<div class="teal-info-box">Adjust customer attributes on the left and click <strong>Predict Churn Risk</strong>.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### CatBoost (Balanced) — Test Metrics")
    m1, m2 = st.columns(2)
    m1.metric("Test ROC-AUC", f"{MODEL_METRICS['Test ROC-AUC']:.4f}")
    m2.metric("Churn F1-Score", f"{MODEL_METRICS['Churn F1-Score']:.4f}")

    m3, m4 = st.columns(2)
    m3.metric("Churn Precision", f"{MODEL_METRICS['Churn Precision']:.4f}")
    m4.metric("Churn Recall", f"{MODEL_METRICS['Churn Recall']:.4f}")
