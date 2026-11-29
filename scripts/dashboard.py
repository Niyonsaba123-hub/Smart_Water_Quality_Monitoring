
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="AquaSense | Water Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT = Path(__file__).resolve().parent.parent

# =========================================
# LOAD MODEL
# =========================================

@st.cache_resource
def load_model():
    model = joblib.load(
        PROJECT / "models" / "water_quality_model.pkl"
    )
    features = joblib.load(
        PROJECT / "models" / "feature_columns.pkl"
    )
    return model, features


try:
    model, features = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# =========================================
# SESSION HISTORY
# =========================================

if "history" not in st.session_state:
    st.session_state.history = []


# =========================================
# CUSTOM DESIGN
# =========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F3F7FC;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #102F50;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] hr {
    border-color: #345574;
}

/* Main headings */
.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #123B61;
    letter-spacing: -1px;
}

.hero-subtitle {
    color: #6C8298;
    font-size: 15px;
    margin-top: 5px;
}

.section-heading {
    color: #163F65;
    font-size: 21px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* Header banner */
.hero-banner {
    background: linear-gradient(120deg, #124B78, #1687B8);
    padding: 28px 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 7px 22px rgba(20, 80, 130, 0.14);
}

.hero-banner h2 {
    color: white;
    font-size: 28px;
    margin: 0;
}

.hero-banner p {
    color: #E0F2FE;
    margin-top: 8px;
    margin-bottom: 0;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1EAF3;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(30, 70, 110, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #607A93;
}

div[data-testid="stMetricValue"] {
    color: #164D7A;
    font-weight: 800;
}

/* Input containers */
div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border: 1px solid #E0EAF3;
    border-radius: 16px;
}

/* Inputs */
div[data-baseweb="input"] {
    border-radius: 8px;
}

/* Buttons */
div.stButton > button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #1769AA, #1687B8);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background: #104D80;
    color: white;
    border: none;
}

/* Result card */
.result-card {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #E0EAF3;
    box-shadow: 0 4px 15px rgba(30, 70, 110, 0.06);
    margin-top: 12px;
}

.result-label {
    font-size: 12px;
    color: #70859A;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    font-size: 34px;
    font-weight: 850;
    margin-top: 8px;
}

/* General cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 650;
    color: #54718B;
}

/* Footer */
.footer {
    text-align: center;
    color: #8296AA;
    padding: 25px 0 5px 0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.markdown("# 💧 AquaSense")

    st.caption("SMART WATER INTELLIGENCE")

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Machine learning model loaded")

    st.markdown("### MODEL INFORMATION")

    st.write("**Algorithm:** Random Forest")
    st.write("**Input parameters:** 10")
    st.write("**Output classes:** 4")

    st.divider()

    st.markdown("### WATER QUALITY CLASSES")

    st.write("🟢 Good")
    st.write("🟡 Fair")
    st.write("🟠 Moderate")
    st.write("🔴 Poor")

    st.divider()

    st.caption("AquaSense Monitoring System")
    st.caption("Version 2.0")


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero-banner">
    <h2>💧 Smart Water Quality Monitoring</h2>
    <p>
        Intelligent water analysis, machine learning predictions
        and environmental insights.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================
# SUMMARY CARDS
# =========================================

total = len(st.session_state.history)

latest = (
    st.session_state.history[-1]["Category"]
    if total > 0 else "No analysis"
)

a, b, c, d = st.columns(4)

with a:
    st.metric("🤖 ML Algorithm", "Random Forest")

with b:
    st.metric("🧪 Input Parameters", "10")

with c:
    st.metric("📊 Total Analyses", total)

with d:
    st.metric("💧 Latest Result", latest)

st.write("")


# =========================================
# DASHBOARD TABS
# =========================================

tab1, tab2, tab3 = st.tabs([
    "🧪 Water Analysis",
    "📁 History & Reports",
    "📈 Model Insights"
])


# =========================================
# TAB 1: WATER ANALYSIS
# =========================================

with tab1:

    st.markdown(
        '<div class="section-heading">Water Sample Analysis</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Enter the water measurements below to generate "
        "a machine learning prediction."
    )

    example = {
        "DO": 10.6,
        "Ammonia": 0.052,
        "Hardness": 454.996939,
        "Temp": 11.15,
        "Alkalinity": 557.374663,
        "Conductivity": 3695.624343,
        "BOD": 2.4,
        "Color": 768.544732,
        "orthophosphate": 0.03,
        "pH": 7.26
    }

    measurements = {}

    with st.form("analysis_form"):

        st.markdown("#### Enter Measurement Values")

        left, right = st.columns(2)

        for i, feature in enumerate(features):

            column = left if i % 2 == 0 else right

            with column:

                measurements[feature] = st.number_input(
                    feature,
                    value=float(example.get(feature, 0)),
                    format="%.6f",
                    key=f"input_{feature}"
                )

        st.caption(
            "Example values are pre-filled from the cleaned dataset. "
            "Replace them with actual measurements when available."
        )

        submitted = st.form_submit_button(
            "🔍 ANALYZE WATER QUALITY",
            use_container_width=True
        )

    # =====================================
    # PROCESS PREDICTION
    # =====================================

    if submitted:

        if not 0 <= measurements["pH"] <= 14:

            st.error("Please enter a valid pH value between 0 and 14.")

        else:

            input_data = pd.DataFrame(
                [measurements],
                columns=features
            )

            prediction = model.predict(input_data)[0]

            probabilities = model.predict_proba(input_data)[0]

            colors = {
                "Good": "#168A60",
                "Fair": "#C69A24",
                "Moderate": "#D68127",
                "Poor": "#D64B4B"
            }

            color = colors.get(prediction, "#1769AA")

            # Save result
            record = {
                "Date and Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                **measurements,
                "Category": prediction
            }

            st.session_state.history.append(record)

            st.divider()

            st.markdown(
                '<div class="section-heading">Analysis Results</div>',
                unsafe_allow_html=True
            )

            # Result card
            st.markdown(f"""
            <div class="result-card"
                 style="border-left:7px solid {color};">

                <div class="result-label">
                    PREDICTED WATER QUALITY CATEGORY
                </div>

                <div class="result-value"
                     style="color:{color};">
                    {prediction}
                </div>

                <p style="color:#70859A;margin-bottom:0;">
                    Random Forest classification result
                </p>

            </div>
            """, unsafe_allow_html=True)

            st.caption(
                "This prediction reproduces the dataset's CCME category. "
                "It does not independently certify drinking-water safety."
            )

            # Probabilities
            st.markdown("#### 📊 Classification Probabilities")

            probability_data = pd.DataFrame({
                "Category": model.classes_,
                "Probability (%)": probabilities * 100
            })

            probability_data = probability_data.sort_values(
                "Probability (%)",
                ascending=False
            )

            chart_col, detail_col = st.columns([1.5, 1])

            with chart_col:

                st.bar_chart(
                    probability_data.set_index("Category"),
                    y="Probability (%)",
                    color="#2185C5"
                )

            with detail_col:

                st.markdown("##### Model Estimates")

                for _, row in probability_data.iterrows():

                    st.write(
                        f"**{row['Category']}** — "
                        f"{row['Probability (%)']:.2f}%"
                    )

                    st.progress(
                        float(row["Probability (%)"] / 100)
                    )

            # Measurement summary
            st.markdown("#### 📋 Measurement Summary")

            summary = pd.DataFrame({
                "Parameter": features,
                "Measurement": [
                    measurements[x] for x in features
                ]
            })

            st.dataframe(
                summary,
                hide_index=True,
                use_container_width=True
            )


# =========================================
# TAB 2: HISTORY AND REPORTS
# =========================================

with tab2:

    st.markdown(
        '<div class="section-heading">Analysis History</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_file = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV Report",
            data=csv_file,
            file_name="water_quality_report.csv",
            mime="text/csv"
        )

        if st.button("Clear Session History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No analysis records yet. "
            "Run a water analysis to create your first record."
        )


# =========================================
# TAB 3: MODEL INSIGHTS
# =========================================

with tab3:

    st.markdown(
        '<div class="section-heading">Machine Learning Insights</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the importance of each input parameter "
        "in the trained Random Forest model."
    )

    if hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({
            "Parameter": features,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance.set_index("Parameter"),
            y="Importance",
            color="#2185C5"
        )

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Feature importance measures contribution to the model's "
            "learned predictions. It does not establish causation."
        )


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>AquaSense | Smart Water Quality Monitoring System</b><br>
    Powered by Python · Streamlit · Random Forest Machine Learning
</div>
""", unsafe_allow_html=True)
