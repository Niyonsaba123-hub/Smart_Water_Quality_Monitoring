import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AquaSense | Smart Water Quality",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# This file is inside the scripts folder.
# The project root is one folder above scripts.
PROJECT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT / "models" / "water_quality_model.pkl"
FEATURE_PATH = PROJECT / "models" / "feature_columns.pkl"


# ============================================================
# 2. CLASSIFICATION DISPLAY SETTINGS
# ============================================================

CLASS_COLORS = {
    "Good": "#168A60",
    "Fair": "#C69A24",
    "Moderate": "#D68127",
    "Poor": "#D64B4B",
}

CLASS_ICONS = {
    "Good": "🟢",
    "Fair": "🟡",
    "Moderate": "🟠",
    "Poor": "🔴",
}

CLASS_DESCRIPTIONS = {
    "Good": "The model classified this sample as Good.",
    "Fair": "The model classified this sample as Fair.",
    "Moderate": "The model classified this sample as Moderate.",
    "Poor": "The model classified this sample as Poor.",
}

# Example values from the cleaned dataset. Replace these with
# actual measured values when performing a real assessment.
EXAMPLE_VALUES = {
    "DO": 10.6,
    "Ammonia": 0.052,
    "Hardness": 454.996939,
    "Temp": 11.15,
    "Alkalinity": 557.374663,
    "Conductivity": 3695.624343,
    "BOD": 2.4,
    "Color": 768.544732,
    "orthophosphate": 0.03,
    "pH": 7.26,
}


# ============================================================
# 3. LOAD THE TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():
    """Load the trained Random Forest model and its feature list."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found: {MODEL_PATH}\n"
            "Place water_quality_model.pkl inside the project's models folder."
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature file was not found: {FEATURE_PATH}\n"
            "Place feature_columns.pkl inside the project's models folder."
        )

    loaded_model = joblib.load(MODEL_PATH)
    loaded_features = joblib.load(FEATURE_PATH)

    return loaded_model, list(loaded_features)


try:
    model, features = load_model()
except Exception as error:
    st.error("The machine-learning model could not be loaded.")
    st.exception(error)
    st.stop()


# Check that all expected input fields are available.
missing_features = [
    feature for feature in features if feature not in EXAMPLE_VALUES
]

if missing_features:
    st.error(
        "The following model features do not have example input values: "
        + ", ".join(missing_features)
    )
    st.stop()


# ============================================================
# 4. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ============================================================
# 5. CUSTOM PROFESSIONAL DESIGN
# ============================================================

st.markdown(
    """
    <style>
    @import url(
      'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap'
    );

    :root {
        --navy: #102A43;
        --blue: #176B87;
        --cyan: #20A4B8;
        --ink: #20364B;
        --muted: #647B90;
        --line: #DCE7EF;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(
                circle at 8% 0%,
                rgba(32,164,184,.09),
                transparent 28%
            ),
            linear-gradient(180deg, #F7FAFC 0%, #EFF5F8 100%);
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1480px;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--navy) !important;
    }

    p, li, label {
        color: var(--ink);
        line-height: 1.6;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #102A43 0%,
            #164B66 100%
        );
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stCaption {
        color: #F2FAFD !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(226,244,250,.2);
    }

    .hero-banner {
        background: linear-gradient(
            115deg,
            #102F4A 0%,
            #176B87 58%,
            #20A4B8 100%
        );
        padding: 34px 38px;
        border-radius: 22px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 14px 34px rgba(16,62,87,.16);
        position: relative;
        overflow: hidden;
    }

    .hero-banner:after {
        content: "💧";
        position: absolute;
        right: 42px;
        top: 4px;
        font-size: 100px;
        opacity: .13;
        transform: rotate(-12deg);
    }

    .hero-banner h1 {
        color: white !important;
        font-size: clamp(25px, 3vw, 35px);
        line-height: 1.2;
        margin: 0;
    }

    .hero-banner p {
        color: #E5F7FB !important;
        font-size: 15px;
        margin: 10px 0 0;
        max-width: 720px;
    }

    .section-heading {
        font-family: 'Manrope', sans-serif;
        color: var(--navy);
        font-size: 23px;
        font-weight: 800;
        margin: 14px 0 7px;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 17px 19px;
        box-shadow: 0 5px 18px rgba(27,66,91,.055);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetricValue"] {
        color: #145B78 !important;
        font-family: 'Manrope', sans-serif !important;
        font-size: 23px !important;
        font-weight: 800 !important;
    }

    [data-testid="stForm"] {
        background: rgba(255,255,255,.97);
        padding: 24px 25px;
        border: 1px solid var(--line);
        border-radius: 18px;
        box-shadow: 0 7px 24px rgba(27,66,91,.055);
    }

    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #29475F !important;
        font-weight: 700 !important;
        font-size: 13px !important;
    }

    div[data-baseweb="input"] > div {
        background: #FBFDFE;
        border: 1px solid #C9D9E4;
        border-radius: 10px;
    }

    div[data-baseweb="input"] input {
        color: #173B53 !important;
        font-weight: 600;
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stDownloadButton"] button {
        background: linear-gradient(
            100deg,
            #176B87 0%,
            #168FA5 100%
        );
        color: #FFFFFF !important;
        border: 0;
        border-radius: 10px;
        min-height: 45px;
        font-weight: 800;
        box-shadow: 0 5px 13px rgba(23,107,135,.18);
    }

    [data-testid="stTabs"] button[role="tab"] {
        color: #5B7185;
        font-weight: 700;
        padding: 11px 15px;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #12647F !important;
        background: rgba(32,164,184,.09);
        border-bottom: 3px solid #20A4B8;
    }

    .classification-card {
        background: #FFFFFF;
        border: 1px solid #DCE7EF;
        border-top: 5px solid var(--class-color);
        border-radius: 14px;
        padding: 17px 8px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,.045);
        min-height: 112px;
    }

    .classification-name {
        color: var(--class-color);
        font-size: 17px;
        font-weight: 900;
        letter-spacing: .3px;
    }

    .classification-description {
        color: #647B90;
        font-size: 12px;
        margin-top: 3px;
    }

    .result-card {
        background: linear-gradient(
            145deg,
            #FFFFFF 0%,
            #F8FCFD 100%
        );
        padding: 27px;
        border-radius: 18px;
        border: 1px solid var(--line);
        box-shadow: 0 8px 24px rgba(27,66,91,.07);
        margin-top: 12px;
        border-left: 8px solid var(--result-color);
    }

    .result-label {
        font-size: 12px;
        color: #647B90;
        font-weight: 800;
        letter-spacing: 1.25px;
    }

    .result-value {
        color: var(--result-color);
        font-family: 'Manrope', sans-serif;
        font-size: 40px;
        font-weight: 900;
        margin-top: 8px;
        line-height: 1.2;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    .footer {
        text-align: center;
        color: #71869A;
        padding: 24px 0 5px;
        font-size: 13px;
    }

    @media (max-width: 768px) {
        .hero-banner {
            padding: 25px 21px;
            border-radius: 17px;
        }

        .hero-banner:after {
            right: 10px;
            font-size: 65px;
        }

        [data-testid="stForm"] {
            padding: 17px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("# 💧 AquaSense")
    st.caption("SMART WATER QUALITY PLATFORM")
    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #E8F4FF, #D7ECFF);
            color: #125A91;
            border: 1px solid #91C8F2;
            border-left: 5px solid #2185C5;
            border-radius: 10px;
            padding: 11px 13px;
            font-weight: 700;
            font-size: 14px;
        ">
            🔵 Machine-learning model loaded
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### MODEL OVERVIEW")
    st.write("**Algorithm:** Random Forest")
    st.write(f"**Input parameters:** {len(features)}")
    st.write(f"**Output classes:** {len(model.classes_)}")

    st.divider()
    st.markdown("### QUALITY CLASSIFICATION")

    for class_name in ["Good", "Fair", "Moderate", "Poor"]:
        st.write(
            f"{CLASS_ICONS[class_name]} **{class_name.upper()}**"
        )

    st.divider()
    st.caption("AquaSense Monitoring System")
    st.caption("Version 3.0")


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="hero-banner">
        <h1>💧 Smart Water Quality Monitoring</h1>
        <p>
            Analyze water measurements, view machine-learning
            classifications, and explore model insights through
            one professional dashboard.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 8. DASHBOARD SUMMARY METRICS
# ============================================================

total_analyses = len(st.session_state.history)

latest_category = (
    st.session_state.latest_result["prediction"]
    if st.session_state.latest_result is not None
    else "No analysis"
)

metric_a, metric_b, metric_c, metric_d = st.columns(4)

with metric_a:
    st.metric("🤖 ML Algorithm", "Random Forest")

with metric_b:
    st.metric("🧪 Input Parameters", str(len(features)))

with metric_c:
    st.metric("📊 Total Analyses", str(total_analyses))

with metric_d:
    st.metric("💧 Latest Result", latest_category)


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

tab_analysis, tab_history, tab_insights = st.tabs(
    [
        "🧪 Water Analysis",
        "📁 History & Reports",
        "📈 Model Insights",
    ]
)


# ============================================================
# 10. TAB 1 - WATER ANALYSIS
# ============================================================

with tab_analysis:
    st.markdown(
        '<div class="section-heading">Water Quality Assessment</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Enter the sample measurements below and select Analyze "
        "to obtain a classification from the trained model."
    )

    # Always show all four possible output classes.
    st.markdown("### Available Water Quality Classes")

    class_columns = st.columns(4)

    class_descriptions = {
        "Good": "Good quality",
        "Fair": "Fair quality",
        "Moderate": "Moderate quality",
        "Poor": "Poor quality",
    }

    for column, class_name in zip(
        class_columns,
        ["Good", "Fair", "Moderate", "Poor"],
    ):
        with column:
            color = CLASS_COLORS[class_name]
            icon = CLASS_ICONS[class_name]

            st.markdown(
                f"""
                <div class="classification-card"
                     style="--class-color:{color};">
                    <div style="font-size:26px;">{icon}</div>
                    <div class="classification-name">
                        {class_name.upper()}
                    </div>
                    <div class="classification-description">
                        {class_descriptions[class_name]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # Input form.
    measurements = {}

    with st.form("water_analysis_form"):
        st.markdown("#### Water Measurement Details")

        left_column, right_column = st.columns(2)

        for index, feature in enumerate(features):
            selected_column = (
                left_column if index % 2 == 0 else right_column
            )

            with selected_column:
                measurements[feature] = st.number_input(
                    label=feature,
                    value=float(EXAMPLE_VALUES[feature]),
                    format="%.6f",
                    key=f"measurement_{feature}",
                )

        st.caption(
            "The initial values are example values from the cleaned "
            "dataset. Replace them with actual sample measurements."
        )

        submitted = st.form_submit_button(
            "🔍 ANALYZE WATER QUALITY",
            use_container_width=True,
        )

    # Process a new prediction only when the form is submitted.
    if submitted:
        if not 0 <= measurements.get("pH", -1) <= 14:
            st.error("Please enter a pH value between 0 and 14.")

        else:
            try:
                input_data = pd.DataFrame(
                    [measurements],
                    columns=features,
                )

                prediction = str(model.predict(input_data)[0])
                probabilities = model.predict_proba(input_data)[0]

                probability_dict = {
                    str(class_name): float(probability)
                    for class_name, probability in zip(
                        model.classes_,
                        probabilities,
                    )
                }

                assessment_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                # Store latest result so it remains visible after reruns.
                st.session_state.latest_result = {
                    "prediction": prediction,
                    "measurements": measurements.copy(),
                    "probabilities": probability_dict,
                    "date": assessment_time,
                }

                # Add this assessment to session history.
                history_record = {
                    "Date and Time": assessment_time,
                    **measurements,
                    "Category": prediction,
                }

                st.session_state.history.append(history_record)

            except Exception as error:
                st.error("Prediction failed. Please check the inputs.")
                st.exception(error)

    # Display the latest prediction, including after a page rerun.
    latest_result = st.session_state.latest_result

    if latest_result is not None:
        prediction = latest_result["prediction"]
        result_color = CLASS_COLORS.get(prediction, "#1769AA")
        result_icon = CLASS_ICONS.get(prediction, "💧")
        result_description = CLASS_DESCRIPTIONS.get(
            prediction,
            "The model completed a classification.",
        )

        st.divider()
        st.markdown("### 💧 WATER QUALITY ASSESSMENT RESULT")

        st.markdown(
            f"""
            <div class="result-card"
                 style="--result-color:{result_color};">
                <div class="result-label">
                    PREDICTED WATER QUALITY CLASS
                </div>
                <div class="result-value">
                    {result_icon} {prediction.upper()}
                </div>
                <div style="color:#526B80;font-size:15px;margin-top:8px;">
                    {result_description}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"Assessment time: {latest_result['date']}"
        )

        # Probability chart and estimates.
        st.markdown("### 📊 Classification Probability Estimates")

        probability_data = pd.DataFrame(
            [
                {
                    "Category": category,
                    "Probability (%)": probability * 100,
                }
                for category, probability
                in latest_result["probabilities"].items()
            ]
        )

        probability_data = probability_data.sort_values(
            "Probability (%)",
            ascending=False,
        )

        chart_column, probability_column = st.columns([1.4, 1])

        with chart_column:
            st.bar_chart(
                probability_data.set_index("Category"),
                y="Probability (%)",
                color="#2185C5",
            )

        with probability_column:
            st.markdown("#### Probability by Class")

            for _, probability_row in probability_data.iterrows():
                category = probability_row["Category"]
                probability = probability_row["Probability (%)"]

                st.write(
                    f"**{category.upper()}** — {probability:.2f}%"
                )

                st.progress(
                    min(max(float(probability / 100), 0.0), 1.0)
                )

        # Measurement summary.
        st.markdown("### 📋 Submitted Measurement Summary")

        measurement_summary = pd.DataFrame(
            {
                "Parameter": features,
                "Measurement": [
                    latest_result["measurements"][feature]
                    for feature in features
                ],
            }
        )

        st.dataframe(
            measurement_summary,
            hide_index=True,
            use_container_width=True,
        )

    else:
        st.info(
            "No water quality assessment has been performed yet. "
            "Enter the measurements above and select Analyze Water Quality "
            "to view the model prediction."
        )

    # Professional water-safety notice.
    st.markdown(
        """
        <style>
        .water-safety-notice {
            background: linear-gradient(135deg, #102A43, #164E78);
            color: #FFFFFF;
            padding: 22px 25px;
            border-left: 6px solid #38BDF8;
            border-radius: 14px;
            margin: 20px 0;
            box-shadow: 0 5px 15px rgba(16, 42, 67, 0.20);
            font-size: 15px;
            line-height: 1.8;
        }

        .water-safety-title {
            color: #7DD3FC !important;
            font-size: 18px;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .water-safety-message {
            color: #FFFFFF !important;
            font-size: 15px;
            margin-bottom: 0;
            line-height: 1.8;
        }

        .water-safety-highlight {
            color: #7DD3FC !important;
            font-weight: bold;
        }
        </style>

        <div class="water-safety-notice">
            <div class="water-safety-title">
                💧 WATER SAFETY NOTICE
            </div>
            <p class="water-safety-message">
                This model predicts the dataset's
                <span class="water-safety-highlight">
                    CCME water quality classification.
                </span>
                It does not independently certify that water is safe to drink.
                Drinking-water safety requires appropriate chemical and
                microbiological testing.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 11. TAB 2 - HISTORY AND REPORTS
# ============================================================

with tab_history:
    st.markdown(
        '<div class="section-heading">Previous Water Assessments</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_report = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Water Quality Report",
            data=csv_report,
            file_name="aqua_sense_water_quality_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if st.button("Clear Session History"):
            st.session_state.history = []
            st.session_state.latest_result = None
            st.rerun()

        st.caption(
            "History is stored in the active Streamlit session. "
            "It is not permanent storage and may be lost when the "
            "session ends or the application restarts."
        )

    else:
        st.info(
            "No assessments have been recorded in this session. "
            "Run a water quality analysis to create the first record."
        )


# ============================================================
# 12. TAB 3 - MODEL INSIGHTS
# ============================================================

with tab_insights:
    st.markdown(
        '<div class="section-heading">Model Performance Insights</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Explore the relative importance of each input parameter "
        "in the trained Random Forest model."
    )

    if hasattr(model, "feature_importances_"):
        importance_data = pd.DataFrame(
            {
                "Parameter": features,
                "Importance": model.feature_importances_,
            }
        )

        importance_data = importance_data.sort_values(
            "Importance",
            ascending=False,
        )

        st.markdown("### Feature Importance")

        st.bar_chart(
            importance_data.set_index("Parameter"),
            y="Importance",
            color="#2185C5",
        )

        st.dataframe(
            importance_data,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Feature importance describes how the model uses input "
            "parameters. It does not prove cause and effect."
        )

    else:
        st.info(
            "Feature importance is not available for this model."
        )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <strong>
            AquaSense | Smart Water Quality Monitoring System
        </strong>
        <br>
        Powered by Python · Streamlit · Random Forest Machine Learning
        <br>
        Educational and monitoring support tool — not a drinking-water
        safety certification system.
    </div>
    """,
    unsafe_allow_html=True,
)
