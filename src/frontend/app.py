from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# The app is expected to be run from the project root:
# streamlit run frontend/app.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "final_dataset" / "Sri_Lanka_Electricity_Generation_15Min_2022_2025.csv"
MODEL_DIR = PROJECT_ROOT / "reports" / "model_results" / "models"
METADATA_PATH = PROJECT_ROOT / "reports" / "model_results" / "reports" / "model_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "reports" / "model_results"
TEST_RESULTS_PATH = RESULTS_DIR / "tables" / "model_comparison_test.csv"
PREDICTIONS_PATH = RESULTS_DIR / "tables" / "test_predictions.csv"

SOURCE_COLUMNS = [
    "Coal_MW", "Oil_CEB_MW", "Oil_IPP_MW", "Major_Hydro_MW",
    "Wind_MW", "Solar_MW", "Biomass_MW", "Mini_Hydro_MW"
]
FEATURE_COLUMNS = SOURCE_COLUMNS + ["Hour", "Day_Of_Week", "Is_Weekend"]
TARGET_COLUMN = "Next_Interval_Total_MW"

SOURCE_LABELS = {
    "Coal_MW": "Coal",
    "Oil_CEB_MW": "Oil (CEB)",
    "Oil_IPP_MW": "Oil (IPP)",
    "Major_Hydro_MW": "Major Hydro",
    "Wind_MW": "Wind",
    "Solar_MW": "Solar",
    "Biomass_MW": "Biomass",
    "Mini_Hydro_MW": "Mini Hydro",
}
SOURCE_COLORS = {
    "Coal_MW": "#64748B",
    "Oil_CEB_MW": "#F97316",
    "Oil_IPP_MW": "#FB923C",
    "Major_Hydro_MW": "#38BDF8",
    "Wind_MW": "#34D399",
    "Solar_MW": "#FACC15",
    "Biomass_MW": "#A3E635",
    "Mini_Hydro_MW": "#818CF8",
}
MODEL_TEST_METRICS = {
    "Linear Regression": {"MAE": 34.51285188133143, "RMSE": 44.98717995822673, "R²": 0.9833856318627315},
    "CatBoost": {"MAE": 34.781845097398794, "RMSE": 48.47726828968261, "R²": 0.9807077639316275},
    "Persistence (current total)": {"MAE": 35.89207527845346, "RMSE": 45.76846373253431, "R²": 0.982803543743103},
}

st.set_page_config(
    page_title="Sri Lanka Electricity Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { color-scheme: dark; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #07111f; color: #e7eef8; }
[data-testid="stHeader"] {
    display: none;
}

[data-testid="stToolbar"] {
    display: none;
}

.block-container {
    padding-top: 2rem;
}
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1450px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif; color: #f4f8ff; }
h1 { letter-spacing: -0.04em; }
p, li, label { color: #b9c7d9; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #101f32, #0c1929);
  border: 1px solid #1d344b; padding: 16px 18px; border-radius: 14px;
}
[data-testid="stMetricLabel"] { color: #9eb0c6; }
[data-testid="stMetricValue"] { color: #f3f8ff; }
div[data-testid="stForm"] { background: #0d1b2b; border: 1px solid #1d344b; border-radius: 16px; padding: 18px; }
.stButton > button, .stFormSubmitButton > button {
  background: #14b8a6; color: #04131d; border: 0; border-radius: 10px;
  font-weight: 700; padding: 0.55rem 1.1rem;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { background: #2dd4bf; color: #04131d; }
[data-testid="stTabs"] button { color: #a9bdd2; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #5eead4; }
div[data-baseweb="select"] > div, .stNumberInput input, .stDateInput input, .stTimeInput input {
  background: #101f32; border-color: #29425b; color: #edf5ff;
}
hr { border-color: #20364d; }
.eyebrow { color:#5eead4; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero {
  background: radial-gradient(circle at 82% 20%, rgba(20,184,166,.19), transparent 32%),
              linear-gradient(135deg,#10243a 0%,#0b1929 62%,#0a1726 100%);
  border:1px solid #1e3a50; border-radius:22px; padding:30px 32px; margin:8px 0 22px;
}
.hero h1 { font-size:2.35rem; margin:.3rem 0 .6rem; }
.hero p { max-width:850px; font-size:1.02rem; line-height:1.65; }
.panel {
  background:#0d1b2b; border:1px solid #1d344b; border-radius:16px;
  padding:18px 20px; margin-bottom:14px;
}
.small-muted { color:#8fa4bb; font-size:.85rem; }
.tag {
 display:inline-block; border:1px solid #245b5a; background:#0c302f; color:#5eead4;
 border-radius:999px; padding:4px 10px; font-size:.76rem; margin-right:6px;
}
div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}

div[data-testid="stRadio"] label {
    white-space: nowrap;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_metadata():
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    import joblib
    from catboost import CatBoostRegressor

    lr_path = MODEL_DIR / "linear_regression_model.joblib"
    cb_path = MODEL_DIR / "catboost_model.cbm"
    models = {}
    if lr_path.exists():
        models["Linear Regression"] = joblib.load(lr_path)
    if cb_path.exists():
        cb = CatBoostRegressor()
        cb.load_model(str(cb_path))
        models["CatBoost"] = cb
    return models


def fmt_num(value, decimals=2):
    try:
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return "—"


def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def find_column(columns, candidates):
    lower = {str(c).lower().replace(" ", "").replace("-", "_"): c for c in columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("-", "_")
        if key in lower:
            return lower[key]
    return None


@st.cache_data(show_spinner=False)
def load_predictions():
    if not PREDICTIONS_PATH.exists():
        return None
    try:
        return pd.read_csv(PREDICTIONS_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_comparison():
    if not TEST_RESULTS_PATH.exists():
        return None
    try:
        return pd.read_csv(TEST_RESULTS_PATH)
    except Exception:
        return None


def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c5d3e2",
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(gridcolor="#20364d", zerolinecolor="#20364d"),
        yaxis=dict(gridcolor="#20364d", zerolinecolor="#20364d"),
    )
    return fig


def page_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.write(description)


def forecasting_page(df, models, metadata):
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Forecasting workspace · Sri Lanka</div>
      <h1>Electricity generation, one interval ahead.</h1>
      <p>Enter the eight generation-source readings for a known 15-minute interval.
      The trained model estimates total generation for the following interval.
      Time-derived features are calculated automatically.</p>

      <span class="tag">15-minute horizon</span>
      <span class="tag">11 model features</span>
      <span class="tag">Linear Regression selected</span>
    </div>
    """, unsafe_allow_html=True)

    # Project resources: clickable external links
    st.markdown(
        """
        [↗ GitHub Repository](https://github.com/Navo-Ama-Perera/sri-lanka-electricity-generation-forecasting)
        &nbsp;&nbsp;·&nbsp;&nbsp;
        [↗ Kaggle Dataset](https://www.kaggle.com/datasets/amaliper/sri-lanka-electricity-generation-20222024/data)
        """
    )

    if not models:
        st.error("Trained model files could not be found. Check the model paths in the README.")
        return

    left, right = st.columns([1.25, .75], gap="large")

    with left:
        st.subheader("Generation inputs")
        st.caption("Enter the known generation readings at the reference time. All values are in MW.")

        with st.form("forecast_form"):
            date_col, time_col = st.columns(2)

            with date_col:
                ref_date = st.date_input(
                    "Reference date",
                    value=datetime.now().date()
                )

            with time_col:
                ref_time = st.time_input(
                    "Reference time",
                    value=datetime.now().replace(
                        second=0, microsecond=0
                    ).time()
                )

            st.markdown("**Generation by source (MW)**")

            values = {}
            cols = st.columns(2)
            defaults = {}

            if df is not None and not df.empty:
                defaults = {
                    c: float(df[c].dropna().median()) if c in df else 0.0
                    for c in SOURCE_COLUMNS
                }

            for i, col in enumerate(SOURCE_COLUMNS):
                with cols[i % 2]:
                    values[col] = st.number_input(
                        SOURCE_LABELS[col],
                        min_value=0.0,
                        value=max(0.0, defaults.get(col, 0.0)),
                        step=1.0,
                        format="%.2f",
                        key=f"input_{col}"
                    )

            model_choice = st.selectbox(
                "Prediction model",
                options=list(models.keys()),
                index=(
                    list(models.keys()).index("Linear Regression")
                    if "Linear Regression" in models else 0
                ),
            )

            submitted = st.form_submit_button(
                "Generate next-interval forecast",
                use_container_width=True
            )

    with right:
        st.subheader("Forecast definition")

        st.markdown("""
        <div class="panel">
          <div class="eyebrow">Input timestamp</div>
          <h3>t</h3>
          <p>Eight source readings recorded at the selected reference time.</p>
          <hr>
          <div class="eyebrow">Prediction timestamp</div>
          <h3>t + 15 minutes</h3>
          <p>Estimated total generation for the next 15-minute interval.</p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Selecting a date and time does not provide future source readings. "
            "The eight MW values must be known or supplied for the reference interval."
        )

    if submitted:
        ref_dt = datetime.combine(ref_date, ref_time)

        hour = ref_dt.hour
        day_of_week = ref_dt.weekday()
        is_weekend = int(day_of_week >= 5)

        row = {
            **values,
            "Hour": hour,
            "Day_Of_Week": day_of_week,
            "Is_Weekend": is_weekend
        }

        X = pd.DataFrame(
            [[row[c] for c in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )

        try:
            prediction = float(models[model_choice].predict(X)[0])
            next_dt = ref_dt + timedelta(minutes=15)

            st.divider()

            st.markdown(
                '<div class="eyebrow">Forecast result</div>',
                unsafe_allow_html=True
            )

            result_col, time_col, sum_col = st.columns(3)

            with result_col:
                st.metric(
                    "Predicted total generation",
                    f"{prediction:,.2f} MW"
                )

            with time_col:
                st.metric(
                    "Forecast interval",
                    next_dt.strftime("%d %b %Y · %H:%M")
                )

            with sum_col:
                st.metric(
                    "Current source total",
                    f"{sum(values.values()):,.2f} MW"
                )

            st.caption(
                f"Model: {model_choice} · Inputs: 8 source readings "
                "+ hour, day of week and weekend indicator."
            )

            st.success("Forecast generated successfully.")

            st.session_state["last_forecast"] = {
                "reference_time": ref_dt.isoformat(),
                "forecast_time": next_dt.isoformat(),
                "model": model_choice,
                "prediction_mw": prediction,
                **values
            }

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def overview_page(df, metadata):
    page_header(
        "01 · PROJECT",
        "Project Overview",
        "Short-horizon electricity generation forecasting using "
        "historical Sri Lankan 15-minute generation data."
    )

    # 1. Project at a glance
    st.subheader("Project at a Glance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", f"{len(df):,}" if df is not None else "—")
    c2.metric("Input Features", "11")
    c3.metric("Forecast Horizon", "15 min")
    c4.metric("Generation Sources", "8")

    st.divider()

    # 2. Background
    st.subheader("Background")

    st.write(
        """
        Electricity generation in Sri Lanka comes from multiple sources,
        including coal, oil, hydro, wind, solar, biomass and mini-hydro.
        The contribution of each source changes over time, resulting in
        variations in the country's total electricity generation.

        Understanding these changes at short intervals can provide useful
        information for monitoring generation patterns and supporting
        short-term operational planning.

        This project explores how historical generation data and
        machine-learning techniques can be used to estimate the total
        electricity generation for the upcoming 15-minute interval.
        """
    )

    # 3. Problem definition
    st.subheader("Problem Definition")

    st.markdown(
        """
        <div class="panel">
            <div class="eyebrow">Identified problem</div>
            <h3>Estimating the next 15-minute total generation</h3>
            <p>
            Electricity generation continuously changes across different
            generation sources. Although the current generation readings
            provide information about the present operating condition,
            they do not directly reveal the total generation in the
            following 15-minute interval.
            </p>
            <p>
            The challenge is to use the generation-source readings and
            time-related information available at the current interval
            to produce an accurate estimate of the next interval's
            total electricity generation.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Research problem:**")

    st.write(
        """
        How effectively can machine-learning regression models predict
        Sri Lanka's total electricity generation 15 minutes ahead using
        the current generation contributions of eight energy sources
        and calendar-time features?
        """
    )

    # 4. Motivation
    st.subheader("Why Address This Problem?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **Changing generation patterns**

            The contributions of different energy sources vary over
            time. Understanding their combined behaviour is important
            when examining short-term generation changes.
            """
        )

    with col2:
        st.markdown(
            """
            **Short-term forecasting**

            An estimate of upcoming total generation can provide
            additional information for generation monitoring,
            analysis and short-term operational planning.
            """
        )

    # 5. Proposed solution
    st.subheader("Proposed Solution")

    st.write(
        """
        This project develops a machine-learning forecasting application
        that estimates the next 15-minute total electricity generation
        from eight current generation-source readings and three
        time-related features.

        Two regression approaches are developed and evaluated:
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **Linear Regression**

            A statistical regression approach used to model the
            relationship between the input features and next-interval
            total generation. Selected as the primary model based on
            validation MAE.
            """
        )

    with col2:
        st.markdown(
            """
            **CatBoost Regressor**

            A gradient-boosted decision-tree model used to investigate
            non-linear relationships and compare forecasting
            performance against Linear Regression.
            """
        )

    st.write(
        """
        Both models are evaluated against a persistence baseline,
        which assumes that the next interval's total generation
        will remain equal to the current interval's total.
        """
    )

    # 6. Project objectives
    st.subheader("Project Objectives")

    objectives = [
        "Collect and consolidate Sri Lankan 15-minute electricity generation data.",
        "Clean, validate and prepare the historical dataset for machine-learning experiments.",
        "Identify relevant generation-source and time-related input features.",
        "Develop Linear Regression and CatBoost models for next-interval forecasting.",
        "Evaluate and compare model performance using MAE, RMSE and R².",
        "Develop an interactive application that accepts generation readings and produces a 15-minute-ahead estimate."
    ]

    for i, objective in enumerate(objectives, start=1):
        st.markdown(f"**{i:02d}.** {objective}")

    # 7. Forecasting process
    st.subheader("How the Proposed System Works")

    st.write(
        """
        The system uses information available at a reference timestamp
        to estimate the total generation for the immediately following
        15-minute interval.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            **01 · Input**

            Eight generation-source readings and the reference
            date and time.
            """
        )

    with col2:
        st.markdown(
            """
            **02 · Processing**

            The application derives the three calendar-time features
            and passes all 11 features to the trained model.
            """
        )

    with col3:
        st.markdown(
            """
            **03 · Forecast**

            The model estimates the total electricity generation
            for the next 15-minute interval.
            """
        )

    # 8. Dataset and prediction scope
    st.subheader("Dataset and Prediction Scope")

    scope_col1, scope_col2 = st.columns(2)

    with scope_col1:
        st.markdown(
            """
            **Dataset**

            - Source: PUCSL generation reports.
            - Period: 2022 – 18 March 2025.
            - Frequency: 15-minute intervals.
            - Generation sources: Eight.
            - Records: 104,146.
            """
        )

    with scope_col2:
        st.markdown(
            """
            **Model configuration**

            - Eight generation-source readings.
            - Hour of the day.
            - Day of the week.
            - Weekend indicator.
            - Total input features: 11.
            - Prediction horizon: 15 minutes.
            """
        )

    st.markdown("**Prediction target:** `Next_Interval_Total_MW`")

    st.write(
        """
        The target represents the sum of the eight generation-source
        values in the following 15-minute record. The application
        does not use `Previous_Interval_Total_MW` as an input feature.
        """
    )

    st.info(
        "The selected timestamp is the reference time for the supplied "
        "generation readings. The model predicts the total generation "
        "15 minutes after that timestamp. Selecting a future timestamp "
        "alone does not provide future generation-source readings."
    )

    # 9. End-to-end workflow
    st.subheader("End-to-End Workflow")

    steps = [
        ("01", "Data collection",
         "Collect Sri Lankan 15-minute electricity generation reports."),
        ("02", "Data preparation",
         "Combine records, validate data and prepare chronological features."),
        ("03", "Model development",
         "Train Linear Regression and CatBoost models and tune CatBoost."),
        ("04", "Model evaluation",
         "Compare model performance using a chronological test set and persistence baseline."),
        ("05", "Application development",
         "Build an interactive application for next-interval generation forecasting.")
    ]

    for num, title, desc in steps:
        with st.container(border=True):
            a, b = st.columns([0.12, 0.88])
            a.markdown(
                f"### <span style='color:#5eead4'>{num}</span>",
                unsafe_allow_html=True
            )
            b.markdown(f"**{title}**  \n{desc}")

    # 10. Scope and limitations
    st.subheader("Project Scope and Limitations")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **Within the project scope**

            - 15-minute-ahead total generation forecasting.
            - Eight electricity generation sources.
            - Calendar-time input features.
            - Regression model development.
            - Performance comparison and evaluation.
            - Interactive local forecasting application.
            """
        )

    with col2:
        st.markdown(
            """
            **Outside the current scope**

            - Long-term electricity demand forecasting.
            - Individual source generation forecasting.
            - Live integration with the national electricity grid.
            - Automated generation scheduling or control.
            - Weather-based forecasting.
            """
        )

    st.divider()

    st.caption(
        "Sri Lanka Electricity Generation Forecasting · "
        "Machine Learning & Pattern Recognition · "
        "15-minute next-interval forecasting"
    )


def dataset_page(df):
    page_header(
        "02 · DATA",
        "Dataset & Data Preparation",
        "Explore the Sri Lankan electricity generation dataset, "
        "data collection, validation, preprocessing and model features."
    )

    # --------------------------------------------------
    # 1. Public dataset
    # --------------------------------------------------

    st.subheader("Public Dataset")

    st.write(
        """
        The dataset used in this project is based on 15-minute
        electricity generation reports published by the Public
        Utilities Commission of Sri Lanka (PUCSL).
        """
    )

    st.markdown(
        """
        <div class="panel">
            <div class="eyebrow">Published dataset · Kaggle</div>
            <h3>Sri Lanka Electricity Generation (2022–2025)</h3>
            <p>
                The public dataset is available on Kaggle. The working
                dataset used for the experiments was further extended
                with additional records up to 18 March 2025.
            </p>
            <a href="https://www.kaggle.com/datasets/amaliper/sri-lanka-electricity-generation-20222024/data"
               target="_blank"
               style="color:#5eead4;font-weight:700;">
                View dataset on Kaggle ↗
            </a>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # --------------------------------------------------
    # 2. Load and prepare display data
    # --------------------------------------------------

    if df is None or df.empty:
        st.error(f"Dataset could not be loaded: {DATA_PATH}")
        return

    df = df.copy()

    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(
            df["Datetime"], errors="coerce"
        )

    valid_sources = [
        col for col in SOURCE_COLUMNS if col in df.columns
    ]

    numeric_sources = df[valid_sources].apply(
        pd.to_numeric, errors="coerce"
    )

    # The preview focuses on the model inputs and target.
    display_columns = (
        ["Datetime"]
        + valid_sources
        + [
            col for col in
            ["Hour", "Day_Of_Week", "Is_Weekend",
             "Next_Interval_Total_MW"]
            if col in df.columns
        ]
    )

    display_df = df[
        [col for col in display_columns if col in df.columns]
    ]

    # --------------------------------------------------
    # 3. Dataset overview
    # --------------------------------------------------

    st.subheader("Dataset Overview")

    date_min = df["Datetime"].min() if "Datetime" in df.columns else None
    date_max = df["Datetime"].max() if "Datetime" in df.columns else None

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Generation sources", f"{len(valid_sources)}")
    c3.metric(
        "Start date",
        date_min.strftime("%d %b %Y") if pd.notna(date_min) else "—"
    )
    c4.metric(
        "End date",
        date_max.strftime("%d %b %Y") if pd.notna(date_max) else "—"
    )

    st.caption(
        "The working dataset contains 15-minute electricity generation "
        "records from 2022 to 18 March 2025."
    )

    st.markdown("**Dataset structure**")

    st.write(
        """
        Each record represents an electricity generation observation
        for a particular 15-minute interval. It contains the timestamp,
        generation readings from eight sources, time-related features
        and the target used for forecasting.
        """
    )

    st.divider()

    # --------------------------------------------------
    # 4. Dataset statistics
    # --------------------------------------------------

    st.subheader("Dataset Statistics")

    st.write(
        """
        The following statistics summarize the generation values
        across the complete working dataset.
        """
    )

    if not numeric_sources.empty:

        stats_df = numeric_sources.describe().T

        stats_df = stats_df.rename(
            index=SOURCE_LABELS,
            columns={
                "count": "Records",
                "mean": "Mean (MW)",
                "std": "Std. Deviation (MW)",
                "min": "Minimum (MW)",
                "25%": "25th Percentile",
                "50%": "Median (MW)",
                "75%": "75th Percentile",
                "max": "Maximum (MW)"
            }
        )

        st.markdown("**Generation statistics by source**")

        st.dataframe(
            stats_df.round(2),
            use_container_width=True
        )

        st.caption(
            "Mean represents the average generation. Median represents "
            "the middle value. Minimum and maximum show the lowest and "
            "highest readings. Standard deviation indicates how much "
            "the readings vary."
        )

        total_generation = numeric_sources.sum(axis=1)

        total_stats = total_generation.describe()

        st.markdown("**Overall generation statistics**")

        a, b, c, d = st.columns(4)

        a.metric(
            "Average total generation",
            f"{total_stats['mean']:,.2f} MW"
        )

        b.metric(
            "Maximum total generation",
            f"{total_stats['max']:,.2f} MW"
        )

        c.metric(
            "Minimum total generation",
            f"{total_stats['min']:,.2f} MW"
        )

        d.metric(
            "Median total generation",
            f"{total_stats['50%']:,.2f} MW"
        )

    st.divider()

    # --------------------------------------------------
    # 5. Data collection
    # --------------------------------------------------

    st.subheader("Data Collection")

    st.write(
        """
        The original data was obtained from PUCSL's 15-minute
        electricity generation reports. These reports provide
        information about the amount of electricity generated
        by different energy sources.

        The collected reporting files were brought together to
        create a continuous dataset for analysis and forecasting.
        """
    )

    collection_steps = [
        (
            "01 · Source identification",
            "Identify the available PUCSL electricity generation reports."
        ),
        (
            "02 · Data extraction",
            "Extract the timestamp and generation readings for the eight sources."
        ),
        (
            "03 · Data consolidation",
            "Combine the collected reporting files into a structured dataset."
        ),
        (
            "04 · Chronological organization",
            "Arrange the records by date and time to preserve the 15-minute sequence."
        )
    ]

    for title, description in collection_steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(description)

    # --------------------------------------------------
    # 6. Data validation and preprocessing
    # --------------------------------------------------

    st.subheader("Data Validation and Preprocessing")

    st.write(
        """
        Before model development, the collected records were
        organized and checked to improve consistency and prepare
        them for machine-learning experiments.
        """
    )

    preparation_steps = [
        (
            "Date and time standardization",
            "Convert timestamps into a consistent datetime format so records can be ordered and compared correctly."
        ),
        (
            "Data consolidation",
            "Combine records from the individual reporting files into one structured dataset."
        ),
        (
            "Numerical data preparation",
            "Represent generation readings as numerical MW values suitable for regression models."
        ),
        (
            "Chronological ordering",
            "Sort the records by timestamp to maintain the correct order of 15-minute observations."
        ),
        (
            "Time feature extraction",
            "Derive the hour, day of the week and weekend indicator from the timestamp."
        ),
        (
            "Generation total validation",
            "Compare the original reported generation total with an independently calculated total based on the eight source readings."
        ),
        (
            "Forecast target preparation",
            "Align each current interval with the calculated total generation in the following 15-minute record."
        )
    ]

    for title, description in preparation_steps:
        with st.expander(title):
            st.write(description)

    st.markdown("**Data quality checks**")

    missing_cells = int(df.isna().sum().sum())

    duplicate_timestamps = (
        int(df["Datetime"].duplicated().sum())
        if "Datetime" in df.columns else 0
    )

    q1, q2, q3 = st.columns(3)

    q1.metric("Missing cells", f"{missing_cells:,}")
    q2.metric("Duplicate timestamps", f"{duplicate_timestamps:,}")
    q3.metric("Generation sources", f"{len(valid_sources)} / 8")

    if missing_cells == 0:
        st.success("No missing cells were detected in the working dataset.")
    else:
        st.warning(
            f"{missing_cells:,} missing cells were detected. "
            "Review the affected columns."
        )

    if duplicate_timestamps == 0:
        st.success("No duplicate timestamps were detected.")
    else:
        st.warning(
            f"{duplicate_timestamps:,} duplicate timestamps were detected."
        )

    st.divider()

    # --------------------------------------------------
    # 7. Reported vs calculated total validation
    # --------------------------------------------------

    st.subheader("Reported vs Calculated Total Generation")

    st.write(
        """
        During dataset preparation, a consistency issue was identified
        between the total generation reported in the original data
        and the total obtained from the individual generation-source
        readings.

        To investigate this, a separate total was calculated using
        the eight source-generation values for each timestamp.
        This allowed the original reported values to be compared
        against an independently derived result.
        """
    )

    st.markdown("**Why was this validation necessary?**")

    st.write(
        """
        The reported total did not always exactly match the combined
        generation values of the eight sources. Differences were
        observed across records, including some larger discrepancies.

        Rather than directly assuming that every reported total
        matched the source-level readings, both values were retained
        in the master dataset for comparison.
        """
    )

    st.markdown("**The two total-generation values**")

    comparison_description = pd.DataFrame([
        {
            "Column": "Reported_Total_MW",
            "Description": "Total generation supplied in the original PUCSL data.",
            "Purpose": "Preserved as the original reported value for comparison and validation."
        },
        {
            "Column": "Calculated_Total_Generation_MW",
            "Description": "Independently calculated total using the eight generation-source readings.",
            "Purpose": "Provides a total consistent with the individual source-level values."
        }
    ])

    st.dataframe(
        comparison_description,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("**What did the comparison reveal?**")

    master_path = (
        PROJECT_ROOT
        / "data"
        / "final_dataset"
        / "Master_Electricity_Dataset.csv"
    )

    if master_path.exists():

        try:
            master_df = pd.read_csv(master_path)

            required_comparison_columns = [
                "Reported_Total_MW",
                "Calculated_Total_Generation_MW"
            ]

            if all(
                col in master_df.columns
                for col in required_comparison_columns
            ):

                reported = pd.to_numeric(
                    master_df["Reported_Total_MW"],
                    errors="coerce"
                )

                calculated = pd.to_numeric(
                    master_df["Calculated_Total_Generation_MW"],
                    errors="coerce"
                )

                difference = (reported - calculated).abs().dropna()

                if not difference.empty:

                    comparison_metrics = pd.DataFrame([
                        {
                            "Statistic": "Mean absolute difference",
                            "Difference (MW)": difference.mean()
                        },
                        {
                            "Statistic": "Median absolute difference",
                            "Difference (MW)": difference.median()
                        },
                        {
                            "Statistic": "95th percentile",
                            "Difference (MW)": difference.quantile(0.95)
                        },
                        {
                            "Statistic": "Maximum absolute difference",
                            "Difference (MW)": difference.max()
                        }
                    ])

                    st.dataframe(
                        comparison_metrics.round(3),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        f"Comparison calculated from {len(difference):,} "
                        "valid records in the master dataset. Differences "
                        "are expressed as absolute MW values."
                    )

                else:
                    st.warning(
                        "No valid reported-versus-calculated comparisons "
                        "were available."
                    )

            else:
                st.warning(
                    "The master dataset does not contain both comparison "
                    "columns. The comparison statistics cannot be calculated."
                )

        except Exception as exc:
            st.warning(
                f"The master dataset comparison could not be loaded: {exc}"
            )

    else:
        st.warning(
            "Master_Electricity_Dataset.csv was not found. "
            "The comparison statistics are not displayed."
        )

    st.info(
        "The reported total was retained for validation, while the "
        "independently calculated total was used to maintain consistency "
        "with the eight individual generation-source readings."
    )

    st.divider()

    # --------------------------------------------------
    # 8. Prediction target preparation
    # --------------------------------------------------

    st.subheader("Preparation of the Prediction Target")

    st.write(
        """
        Once the generation totals had been calculated and prepared,
        the next step was to create the target for forecasting.

        Each current interval was associated with the calculated
        total generation from the following chronological
        15-minute record. This produced the target used by the
        regression models.
        """
    )

    target_info = pd.DataFrame([
        {
            "Column": "Calculated_Total_Generation_MW",
            "Meaning": "Calculated total from the eight source readings at a particular timestamp.",
            "Role": "Provides the generation total used to construct the forecasting target."
        },
        {
            "Column": "Next_Interval_Total_MW",
            "Meaning": "Calculated total from the following 15-minute record.",
            "Role": "Target that the machine-learning models learn to predict."
        }
    ])

    st.dataframe(
        target_info,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("**Example of the forecasting data alignment**")

    example_df = pd.DataFrame([
        {
            "Current interval": "10:00",
            "Model input": "Generation readings at 10:00",
            "Prediction target": "Total generation at 10:15"
        },
        {
            "Current interval": "10:15",
            "Model input": "Generation readings at 10:15",
            "Prediction target": "Total generation at 10:30"
        },
        {
            "Current interval": "10:30",
            "Model input": "Generation readings at 10:30",
            "Prediction target": "Total generation at 10:45"
        }
    ])

    st.dataframe(
        example_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The model learns from information available at the current "
        "interval and estimates the calculated total generation "
        "for the next 15-minute interval."
    )

    st.divider()

    # --------------------------------------------------
    # 9. The 11 model input features
    # --------------------------------------------------

    st.subheader("Model Input Features")

    st.write(
        """
        The final forecasting models use 11 input features.
        These consist of eight generation-source readings and
        three time-related features.
        """
    )

    feature_definitions = [
        {
            "Feature": "Coal_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from coal at the current interval.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Oil_CEB_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from CEB oil-based generation.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Oil_IPP_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from oil-based independent power producers.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Major_Hydro_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated by major hydropower plants.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Wind_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from wind power.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Solar_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from solar power.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Biomass_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated from biomass.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Mini_Hydro_MW",
            "Category": "Generation source",
            "Meaning": "Electricity generated by mini-hydropower plants.",
            "Preparation": "Extracted from the PUCSL generation reports."
        },
        {
            "Feature": "Hour",
            "Category": "Time feature",
            "Meaning": "Hour of the day, ranging from 0 to 23.",
            "Preparation": "Derived automatically from the timestamp."
        },
        {
            "Feature": "Day_Of_Week",
            "Category": "Time feature",
            "Meaning": "Day of the week, Monday = 0 through Sunday = 6.",
            "Preparation": "Derived automatically from the timestamp."
        },
        {
            "Feature": "Is_Weekend",
            "Category": "Time feature",
            "Meaning": "Indicates whether the day is Saturday or Sunday.",
            "Preparation": "Derived from the day of the week; 1 = weekend and 0 = weekday."
        }
    ]

    feature_df = pd.DataFrame(feature_definitions)

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The eight generation-source features describe the current "
        "generation level. The three time features describe when "
        "those readings were recorded."
    )

    st.divider()

    # --------------------------------------------------
    # 10. Dataset preview
    # --------------------------------------------------

    st.subheader("Prepared Dataset Preview")

    st.write(
        """
        The table below shows sample records from the final
        forecasting dataset, including the generation readings,
        time-related features and prediction target.
        """
    )

    st.dataframe(
        display_df.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # 11. Generation source analysis
    # --------------------------------------------------

    st.subheader("Generation by Source")

    if valid_sources:

        source_means = (
            numeric_sources.mean()
            .rename(index=SOURCE_LABELS)
            .sort_values(ascending=False)
            .reset_index()
        )

        source_means.columns = [
            "Generation Source",
            "Average MW"
        ]

        fig = px.bar(
            source_means,
            x="Generation Source",
            y="Average MW",
            color="Generation Source",
            color_discrete_sequence=list(SOURCE_COLORS.values()),
            title="Average generation by electricity source"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    # --------------------------------------------------
    # 12. Total generation over time
    # --------------------------------------------------

    if "Datetime" in df.columns and valid_sources:

        st.subheader("Total Generation Over Time")

        time_df = df[["Datetime"] + valid_sources].copy()

        time_df["Total_Generation_MW"] = (
            time_df[valid_sources]
            .apply(pd.to_numeric, errors="coerce")
            .sum(axis=1)
        )

        if len(time_df) > 12000:
            time_df = time_df.iloc[
                ::max(1, len(time_df) // 12000)
            ]

        fig = px.line(
            time_df,
            x="Datetime",
            y="Total_Generation_MW",
            title="Calculated total electricity generation over time",
            labels={
                "Datetime": "Date and time",
                "Total_Generation_MW": "Total generation (MW)"
            }
        )

        fig.update_traces(
            line=dict(color="#2dd4bf", width=1.4)
        )

        st.plotly_chart(
            chart_layout(fig, 420),
            use_container_width=True
        )

    # --------------------------------------------------
    # 13. Summary
    # --------------------------------------------------

    st.divider()

    st.subheader("Dataset Preparation Summary")

    st.write(
        """
        The final dataset provides a chronological representation
        of Sri Lankan electricity generation at 15-minute intervals.

        During preparation, the original reported generation totals
        were compared with independently calculated totals to
        identify inconsistencies in the source data. The calculated
        totals were then used to prepare a consistent forecasting
        target.

        The final model configuration uses eight generation-source
        readings and three time-related features to estimate the
        total electricity generation in the next 15-minute interval.
        """
    )




def model_development_page(metadata):
    st.markdown("## Model development")
    st.markdown(
        "This section explains the machine-learning models used to forecast "
        "Sri Lanka's electricity generation for the next 15-minute interval."
    )

    # --------------------------------------------------
    # 1. Input features
    # --------------------------------------------------
    st.markdown("### Input features")

    st.markdown(
        "The models use 11 input features to estimate the total electricity "
        "generation for the next 15-minute interval."
    )

    source_features = [
        "Coal_MW",
        "Oil_CEB_MW",
        "Oil_IPP_MW",
        "Major_Hydro_MW",
        "Wind_MW",
        "Solar_MW",
        "Biomass_MW",
        "Mini_Hydro_MW",
    ]

    time_features = [
        "Hour",
        "Day_Of_Week",
        "Is_Weekend",
    ]

    st.markdown("**Generation-source readings (8 features)**")
    st.write(", ".join(source_features))

    st.markdown("**Time-related features (3 features)**")
    st.write(", ".join(time_features))

    st.markdown(
        "**Prediction target:** Total electricity generation (MW) "
        "for the next 15-minute interval."
    )

    # --------------------------------------------------
    # 2. Data splitting
    # --------------------------------------------------
    st.markdown("### Training and testing strategy")

    st.markdown(
        "The dataset is divided into three parts based on time order. "
        "The records are not shuffled, so earlier records are used before "
        "later records."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Training data", "70%")

    with col2:
        st.metric("Validation data", "15%")

    with col3:
        st.metric("Testing data", "15%")

    st.markdown(
        """
        - **Training set:** Used to train the machine-learning models.
        - **Validation set:** Used to compare models and select the best model.
        - **Test set:** Used at the end to evaluate the selected models on
          unseen data.
        """
    )

    # --------------------------------------------------
    # 3. Models used
    # --------------------------------------------------
    st.markdown("### Models used")

    st.markdown(
        "Three approaches were compared. Two are machine-learning models, "
        "while the third is a simple reference method."
    )

    st.markdown("#### 1. Linear Regression")
    st.markdown("**Basic machine-learning model / baseline model**")

    st.write(
        "Linear Regression is a simple regression model that learns how "
        "the input features are related to electricity generation. "
        "It was included as a basic model to provide a starting point "
        "for comparing forecasting performance."
    )

    st.write(
        "**Why was it used?** It is easy to understand, relatively simple "
        "to train, and helps us check whether a more advanced model can "
        "provide better predictions."
    )

    st.markdown("---")

    st.markdown("#### 2. CatBoost Regressor")
    st.markdown("**Advanced machine-learning model**")

    st.write(
        "CatBoost is an advanced model that combines multiple decision "
        "trees to make predictions. Unlike a simple linear model, it can "
        "learn more complex relationships between the generation sources "
        "and time-related features."
    )

    st.write(
        "**Why was it used?** It was included to investigate whether "
        "a more advanced model could improve the forecasting results "
        "compared with Linear Regression."
    )

    st.write(
        "Different CatBoost settings were tested using the validation "
        "data. The selected configuration used a depth of 6, a learning "
        "rate of 0.05, and 800 iterations."
    )

    st.markdown("---")

    st.markdown("#### 3. Persistence")
    st.markdown("**Simple reference baseline (not a machine-learning model)**")

    st.write(
        "The persistence method uses the current interval's total "
        "generation as the estimate for the next 15-minute interval."
    )

    st.write(
        "**Why was it used?** It provides a simple reference point. "
        "By comparing the machine-learning models against this method, "
        "we can check whether the models provide better forecasts than "
        "simply using the current total."
    )

    # --------------------------------------------------
    # 4. Model selection
    # --------------------------------------------------
    st.markdown("### Model selection")

    st.write(
        "The models were compared using the validation data. "
        "Mean Absolute Error (MAE) was used as the main selection measure. "
        "A lower MAE means that the predictions are closer to the actual "
        "generation values on average."
    )

    st.markdown(
        """
        - Linear Regression achieved the lowest validation MAE.
        - Persistence provided a simple reference for comparison.
        - CatBoost was evaluated as the advanced machine-learning model.
        """
    )

    st.success(
        "Linear Regression was selected as the final forecasting model "
        "because it achieved the lowest validation MAE."
    )

    # --------------------------------------------------
    # 5. Other models and final configuration
    # --------------------------------------------------
    st.markdown("### Final model configuration")

    st.write(
        "The application uses the trained Linear Regression model "
        "for its main forecasting predictions. CatBoost was also trained "
        "and evaluated as the advanced model. Persistence was used only "
        "for performance comparison and does not require a trained model."
    )

    st.markdown(
        """
        **Models included in this project:**
        - Linear Regression – final selected model.
        - CatBoost Regressor – advanced model used for comparison.
        - Persistence – non-machine-learning reference method.

        No additional trained machine-learning models are included in the
        current model comparison.
        """
    )


def model_evaluation_page(df, models):
    import math

    page_header(
        "04 · Evaluation",
        "Model evaluation",
        "Compare the two machine-learning models against a simple reference baseline using the same chronological test dataset."
    )

    # ---------------------------------------------------------
    # Styling and spacing
    # ---------------------------------------------------------
    st.markdown("""
        <style>
        .evaluation-gap {
            height: 28px;
        }
        .evaluation-small-gap {
            height: 16px;
        }
        div[data-testid="stMetric"] {
            padding: 14px 12px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 10px;
            min-height: 105px;
        }
        </style>
    """, unsafe_allow_html=True)

    def section_gap():
        st.markdown(
            '<div class="evaluation-gap"></div>',
            unsafe_allow_html=True
        )

    def small_gap():
        st.markdown(
            '<div class="evaluation-small-gap"></div>',
            unsafe_allow_html=True
        )

    # ---------------------------------------------------------
    # Load predictions from all three approaches
    # ---------------------------------------------------------
    predictions_path = (
        PROJECT_ROOT
        / "reports"
        / "model_results"
        / "tables"
        / "test_predictions_all_models.csv"
    )

    if not predictions_path.exists():
        st.error(
            "The combined test predictions file was not found. "
            "Please check reports/model_results/tables/"
            "test_predictions_all_models.csv"
        )
        return

    preds = pd.read_csv(predictions_path)

    required_columns = [
        "Datetime",
        "actual_MW",
        "predicted_MW",
        "model"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in preds.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        return

    preds["Datetime"] = pd.to_datetime(
        preds["Datetime"], errors="coerce"
    )

    preds["actual_MW"] = pd.to_numeric(
        preds["actual_MW"], errors="coerce"
    )

    preds["predicted_MW"] = pd.to_numeric(
        preds["predicted_MW"], errors="coerce"
    )

    preds = preds.dropna(
        subset=["Datetime", "actual_MW", "predicted_MW", "model"]
    ).copy()

    preds["Residual"] = (
        preds["actual_MW"] - preds["predicted_MW"]
    )

    preds["Absolute Error"] = preds["Residual"].abs()

    model_order = [
        "Linear Regression",
        "CatBoost",
        "Persistence (current total)"
    ]

    model_names = [
        name for name in model_order
        if name in preds["model"].unique()
    ]

    if not model_names:
        st.error("No recognised model predictions were found.")
        return

    # ---------------------------------------------------------
    # Calculate the five agreed evaluation metrics
    # ---------------------------------------------------------
    def calculate_metrics(model_df):
        actual = model_df["actual_MW"]
        predicted = model_df["predicted_MW"]

        errors = actual - predicted
        absolute_errors = errors.abs()

        mae = absolute_errors.mean()
        rmse = math.sqrt((errors ** 2).mean())
        max_error = absolute_errors.max()

        total_variation = (
            (actual - actual.mean()) ** 2
        ).sum()

        if total_variation != 0:
            r2 = 1 - (
                (errors ** 2).sum() / total_variation
            )
        else:
            r2 = float("nan")

        # Exclude zero actual values to avoid division by zero.
        non_zero_actual = actual != 0

        if non_zero_actual.any():
            mape = (
                (
                    absolute_errors[non_zero_actual]
                    / actual[non_zero_actual].abs()
                ).mean() * 100
            )
        else:
            mape = float("nan")

        return {
            "MAE": mae,
            "RMSE": rmse,
            "R²": r2,
            "MAPE": mape,
            "Max Error": max_error
        }

    model_metrics = {}

    for model_name in model_names:
        model_df = preds[
            preds["model"] == model_name
        ].copy()

        model_metrics[model_name] = calculate_metrics(model_df)

    # ---------------------------------------------------------
    # Section 1: Metric explanations
    # ---------------------------------------------------------
    st.subheader("Understanding the evaluation metrics")

    st.write(
        "The following five metrics are used to assess how accurately "
        "each approach predicts the next 15-minute generation total."
    )

    metric_explanations = pd.DataFrame([
        {
            "Metric": "MAE",
            "Purpose": "Average absolute prediction error",
            "Better result": "Lower"
        },
        {
            "Metric": "RMSE",
            "Purpose": "Penalises larger prediction errors",
            "Better result": "Lower"
        },
        {
            "Metric": "R²",
            "Purpose": "Explains variation in generation",
            "Better result": "Higher"
        },
        {
            "Metric": "MAPE",
            "Purpose": "Average percentage prediction error",
            "Better result": "Lower"
        },
        {
            "Metric": "Max Error",
            "Purpose": "Largest individual absolute prediction error",
            "Better result": "Lower"
        }
    ])

    st.dataframe(
        metric_explanations,
        use_container_width=True,
        hide_index=True
    )

    section_gap()

    # ---------------------------------------------------------
    # Section 2: Overall model comparison
    # ---------------------------------------------------------
    st.subheader("Overall test-set comparison")

    st.write(
        "All approaches are evaluated using the same chronological "
        "test records. Lower error values indicate more accurate "
        "predictions, while a higher R² indicates a better fit."
    )

    comparison_rows = []

    for model_name in model_names:
        values = model_metrics[model_name]

        comparison_rows.append({
            "Approach": model_name,
            "MAE (MW)": values["MAE"],
            "RMSE (MW)": values["RMSE"],
            "R²": values["R²"],
            "MAPE (%)": values["MAPE"],
            "Max Error (MW)": values["Max Error"]
        })

    comparison_df = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison_df.style.format({
            "MAE (MW)": "{:.2f}",
            "RMSE (MW)": "{:.2f}",
            "R²": "{:.4f}",
            "MAPE (%)": "{:.2f}%",
            "Max Error (MW)": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    small_gap()

    st.caption(
        "MAE, RMSE and Max Error are measured in MW. "
        "MAPE is expressed as a percentage. "
        "R² is unitless."
    )

    section_gap()

    # ---------------------------------------------------------
    # Section 3: Compare error metrics visually
    # ---------------------------------------------------------
    st.subheader("Visual comparison of prediction errors")

    error_comparison = comparison_df.melt(
        id_vars=["Approach"],
        value_vars=[
            "MAE (MW)",
            "RMSE (MW)",
            "Max Error (MW)"
        ],
        var_name="Metric",
        value_name="Error (MW)"
    )

    fig = px.bar(
        error_comparison,
        x="Approach",
        y="Error (MW)",
        color="Metric",
        barmode="group",
        title="Prediction error comparison"
    )

    fig.update_layout(
        height=440,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.25,
            xanchor="center",
            x=0.5
        ),
        margin=dict(l=50, r=30, t=75, b=120),
        xaxis_title="Approach",
        yaxis_title="Error (MW)"
    )

    st.plotly_chart(
        chart_layout(fig, 440),
        use_container_width=True,
        key="overall_error_comparison"
    )

    section_gap()

    # ---------------------------------------------------------
    # Section 4: Individual model evaluation
    # ---------------------------------------------------------
    st.subheader("Individual approach evaluation")

    st.write(
        "Select an approach to inspect its test-set metrics, "
        "prediction behaviour and residual errors."
    )

    tabs = st.tabs(model_names)

    for tab, model_name in zip(tabs, model_names):

        with tab:
            model_df = preds[
                preds["model"] == model_name
            ].copy()

            values = model_metrics[model_name]

            section_gap()

            st.markdown(f"#### {model_name}")

            if model_name == "Linear Regression":
                st.write(
                    "A regression-based machine-learning approach "
                    "used to estimate the next 15-minute generation total."
                )

            elif model_name == "CatBoost":
                st.write(
                    "A gradient-boosting machine-learning approach "
                    "used to model relationships between generation "
                    "sources and time-based features."
                )

            else:
                st.write(
                    "A reference baseline that uses the current "
                    "generation total as the prediction for the next interval."
                )

            st.caption(
                f"Test records evaluated: {len(model_df):,}"
            )

            # Five metric cards
            metric_columns = st.columns(5)

            metric_details = [
                ("MAE", f"{values['MAE']:.2f}", "MW"),
                ("RMSE", f"{values['RMSE']:.2f}", "MW"),
                ("R²", f"{values['R²']:.4f}", ""),
                ("MAPE", f"{values['MAPE']:.2f}", "%"),
                ("Max Error", f"{values['Max Error']:.2f}", "MW")
            ]

            for col, (label, value, unit) in zip(
                metric_columns, metric_details
            ):
                with col:
                    col.metric(
                        label,
                        f"{value} {unit}".strip()
                    )

            section_gap()

            # Reduce plotted points while preserving the full
            # dataset for metric calculations.
            plot_step = max(
                1, len(model_df) // 2000
            )

            plot_df = (
                model_df.sort_values("Datetime")
                .iloc[::plot_step]
                .copy()
            )

            # Actual vs predicted over time
            st.markdown("#### Actual vs predicted generation")

            st.write(
                "This chart compares the actual generation total "
                "with the predicted total across the test period."
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=plot_df["Datetime"],
                y=plot_df["actual_MW"],
                mode="lines",
                name="Actual generation",
                line=dict(width=1.6)
            ))

            fig.add_trace(go.Scatter(
                x=plot_df["Datetime"],
                y=plot_df["predicted_MW"],
                mode="lines",
                name="Predicted generation",
                line=dict(width=1.6)
            ))

            fig.update_layout(
                title="Generation over the test period",
                xaxis_title="Date and time",
                yaxis_title="Generation (MW)",
                height=420,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.28,
                    xanchor="center",
                    x=0.5
                ),
                margin=dict(l=50, r=30, t=75, b=110)
            )

            st.plotly_chart(
                chart_layout(fig, 420),
                use_container_width=True,
                key=f"{model_name}_time_series"
            )

            section_gap()

            # Scatter plot
            st.markdown("#### Actual vs predicted values")

            st.write(
                "Points closer to the diagonal reference line "
                "represent more accurate predictions."
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=model_df["actual_MW"],
                y=model_df["predicted_MW"],
                mode="markers",
                name="Predictions",
                marker=dict(size=5, opacity=0.4)
            ))

            minimum = min(
                model_df["actual_MW"].min(),
                model_df["predicted_MW"].min()
            )

            maximum = max(
                model_df["actual_MW"].max(),
                model_df["predicted_MW"].max()
            )

            fig.add_trace(go.Scatter(
                x=[minimum, maximum],
                y=[minimum, maximum],
                mode="lines",
                name="Perfect prediction",
                line=dict(dash="dash", width=2)
            ))

            fig.update_layout(
                title="Prediction accuracy",
                xaxis_title="Actual generation (MW)",
                yaxis_title="Predicted generation (MW)",
                height=420,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.25,
                    xanchor="center",
                    x=0.5
                ),
                margin=dict(l=50, r=30, t=75, b=110)
            )

            st.plotly_chart(
                chart_layout(fig, 420),
                use_container_width=True,
                key=f"{model_name}_scatter"
            )

            section_gap()

            # Residual analysis
            st.markdown("#### Prediction error analysis")

            st.write(
                "Residuals represent the difference between actual "
                "and predicted generation. This helps identify whether "
                "the approach tends to overpredict or underpredict."
            )

            left, right = st.columns(2, gap="large")

            with left:
                fig = px.histogram(
                    model_df,
                    x="Residual",
                    nbins=45,
                    title="Residual distribution"
                )

                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_width=2
                )

                fig.update_layout(
                    height=380,
                    showlegend=False,
                    margin=dict(l=45, r=20, t=75, b=65),
                    xaxis_title="Residual (MW)",
                    yaxis_title="Number of predictions"
                )

                st.plotly_chart(
                    chart_layout(fig, 380),
                    use_container_width=True,
                    key=f"{model_name}_residual_hist"
                )

            with right:
                fig = px.scatter(
                    model_df,
                    x="predicted_MW",
                    y="Residual",
                    opacity=0.4,
                    title="Residual vs predicted generation"
                )

                fig.add_hline(
                    y=0,
                    line_dash="dash",
                    line_width=2
                )

                fig.update_layout(
                    height=380,
                    showlegend=False,
                    margin=dict(l=45, r=20, t=75, b=65),
                    xaxis_title="Predicted generation (MW)",
                    yaxis_title="Residual (MW)"
                )

                st.plotly_chart(
                    chart_layout(fig, 380),
                    use_container_width=True,
                    key=f"{model_name}_residual_scatter"
                )

            section_gap()

            # Largest prediction errors
            st.markdown("#### Largest prediction errors")

            st.write(
                "The following records show where this approach "
                "produced its largest absolute prediction errors."
            )

            error_table = model_df.nlargest(
                10, "Absolute Error"
            )[
                [
                    "Datetime",
                    "actual_MW",
                    "predicted_MW",
                    "Residual",
                    "Absolute Error"
                ]
            ].rename(columns={
                "Datetime": "Date and time",
                "actual_MW": "Actual (MW)",
                "predicted_MW": "Predicted (MW)",
                "Residual": "Residual (MW)",
                "Absolute Error": "Absolute Error (MW)"
            })

            st.dataframe(
                error_table.style.format({
                    "Actual (MW)": "{:.2f}",
                    "Predicted (MW)": "{:.2f}",
                    "Residual (MW)": "{:.2f}",
                    "Absolute Error (MW)": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            section_gap()

    # ---------------------------------------------------------
    # Section 5: CatBoost feature importance
    # ---------------------------------------------------------
    st.subheader("CatBoost feature importance")

    st.write(
        "Feature importance indicates how much each input feature "
        "contributes to the CatBoost model's predictions. "
        "Higher importance indicates greater influence within "
        "this model; it does not establish causation."
    )

    if "CatBoost" in models:
        try:
            importance_values = (
                models["CatBoost"].get_feature_importance()
            )

            importance_df = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Importance": importance_values
            }).sort_values(
                "Importance", ascending=True
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="CatBoost feature importance"
            )

            fig.update_layout(
                height=450,
                showlegend=False,
                margin=dict(l=50, r=30, t=75, b=65),
                xaxis_title="Importance",
                yaxis_title="Input feature"
            )

            st.plotly_chart(
                chart_layout(fig, 450),
                use_container_width=True,
                key="catboost_feature_importance"
            )

        except Exception as exc:
            st.info(
                f"Feature importance could not be displayed: {exc}"
            )
    else:
        st.info(
            "The CatBoost model is not available for feature importance."
        )

    section_gap()

    # ---------------------------------------------------------
    # Section 6: Evaluation summary
    # ---------------------------------------------------------
    st.subheader("Evaluation summary")

    best_mae_model = min(
        model_metrics,
        key=lambda name: model_metrics[name]["MAE"]
    )

    best_rmse_model = min(
        model_metrics,
        key=lambda name: model_metrics[name]["RMSE"]
    )

    best_r2_model = max(
        model_metrics,
        key=lambda name: model_metrics[name]["R²"]
    )

    best_mape_model = min(
        model_metrics,
        key=lambda name: model_metrics[name]["MAPE"]
    )

    best_max_error_model = min(
        model_metrics,
        key=lambda name: model_metrics[name]["Max Error"]
    )

    st.markdown(
        f"""
        - **Lowest MAE:** {best_mae_model}
        - **Lowest RMSE:** {best_rmse_model}
        - **Highest R²:** {best_r2_model}
        - **Lowest MAPE:** {best_mape_model}
        - **Lowest maximum error:** {best_max_error_model}
        """
    )

    st.caption(
        "The evaluation results describe performance on the held-out "
        "chronological test set. They do not guarantee future performance."
    )


def discussion_findings_page(df=None, models=None):

    import math
    import plotly.express as px
    import plotly.graph_objects as go

    page_header(
        "05 · Findings",
        "Discussion & findings",
        "A critical interpretation of the forecasting experiment, "
        "model performance, dataset behaviour and practical applications."
    )

    # ---------------------------------------------------------
    # Styling and spacing
    # ---------------------------------------------------------
    st.markdown("""
        <style>
        .findings-gap {
            height: 30px;
        }
        .findings-small-gap {
            height: 16px;
        }
        .finding-card {
            padding: 16px;
            border: 1px solid rgba(128,128,128,0.25);
            border-radius: 10px;
            min-height: 125px;
        }
        </style>
    """, unsafe_allow_html=True)

    def gap():
        st.markdown(
            '<div class="findings-gap"></div>',
            unsafe_allow_html=True
        )

    def small_gap():
        st.markdown(
            '<div class="findings-small-gap"></div>',
            unsafe_allow_html=True
        )

    # ---------------------------------------------------------
    # Load test predictions
    # ---------------------------------------------------------
    predictions_path = (
        PROJECT_ROOT
        / "reports"
        / "model_results"
        / "tables"
        / "test_predictions_all_models.csv"
    )

    if not predictions_path.exists():
        st.error(
            "The combined test predictions file was not found. "
            "Please check the model_results/tables folder."
        )
        return

    predictions = pd.read_csv(predictions_path)

    required_columns = [
        "Datetime",
        "actual_MW",
        "predicted_MW",
        "model"
    ]

    missing = [
        col for col in required_columns
        if col not in predictions.columns
    ]

    if missing:
        st.error(f"Missing prediction columns: {missing}")
        return

    predictions["Datetime"] = pd.to_datetime(
        predictions["Datetime"], errors="coerce"
    )

    for col in ["actual_MW", "predicted_MW"]:
        predictions[col] = pd.to_numeric(
            predictions[col], errors="coerce"
        )

    predictions = predictions.dropna(
        subset=required_columns
    ).copy()

    predictions["Residual"] = (
        predictions["actual_MW"]
        - predictions["predicted_MW"]
    )

    predictions["Absolute Error"] = (
        predictions["Residual"].abs()
    )

    model_order = [
        "Linear Regression",
        "CatBoost",
        "Persistence (current total)"
    ]

    model_names = [
        name for name in model_order
        if name in predictions["model"].unique()
    ]

    if len(model_names) != 3:
        st.warning(
            "The prediction file does not contain all three expected "
            "approaches. Results will be displayed for the available "
            "approaches only."
        )

    if not model_names:
        st.error("No recognised model predictions were found.")
        return

    # ---------------------------------------------------------
    # Calculate all five test metrics
    # ---------------------------------------------------------
    def calculate_metrics(model_df):

        actual = model_df["actual_MW"]
        predicted = model_df["predicted_MW"]

        errors = actual - predicted
        absolute_errors = errors.abs()

        mae = absolute_errors.mean()
        mse = (errors ** 2).mean()
        rmse = math.sqrt(mse)
        max_error = absolute_errors.max()

        total_variation = (
            (actual - actual.mean()) ** 2
        ).sum()

        if total_variation > 0:
            r2 = 1 - (
                (errors ** 2).sum() / total_variation
            )
        else:
            r2 = float("nan")

        non_zero = actual != 0

        if non_zero.any():
            mape = (
                absolute_errors[non_zero]
                / actual[non_zero].abs()
            ).mean() * 100
        else:
            mape = float("nan")

        return {
            "MAE": mae,
            "RMSE": rmse,
            "R²": r2,
            "MAPE": mape,
            "Max Error": max_error
        }

    test_metrics = {}

    for name in model_names:
        model_df = predictions[
            predictions["model"] == name
        ].copy()

        test_metrics[name] = calculate_metrics(model_df)

    # ---------------------------------------------------------
    # Validation results from the training experiment
    # ---------------------------------------------------------
    validation_metrics = {
        "Linear Regression": {
            "MAE": 29.82265685364549,
            "RMSE": 39.721588743647345,
            "R²": 0.9834219480538803
        },
        "CatBoost": {
            "MAE": 55.850561933897964,
            "RMSE": 67.56066333287266,
            "R²": 0.9520412246352559
        },
        "Persistence (current total)": {
            "MAE": 31.381961336576623,
            "RMSE": 40.29614559278753,
            "R²": 0.9829388897731036
        }
    }

    # ---------------------------------------------------------
    # Page introduction
    # ---------------------------------------------------------
    st.markdown("""
    This section examines what the experimental results reveal about
    short-term electricity generation forecasting. It compares the
    validation and test results, discusses the behaviour of the
    available data, and explains the practical role of each approach.
    """)

    gap()

    # =========================================================
    # 01. OVERALL EXPERIMENTAL FINDINGS
    # =========================================================
    st.subheader("01 · Overall experimental findings")

    st.write(
        "The experiment compared Linear Regression and CatBoost "
        "against a Persistence reference baseline. All three approaches "
        "were evaluated using the same chronological test period."
    )

    lr = test_metrics.get("Linear Regression")
    cb = test_metrics.get("CatBoost")
    persistence = test_metrics.get(
        "Persistence (current total)"
    )

    if lr and cb and persistence:

        difference = (
            cb["MAE"] - lr["MAE"]
        )

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.metric(
                "Selected model",
                "Linear Regression"
            )
            st.caption(
                "Selected using validation MAE."
            )

        with col2:
            st.metric(
                "Test MAE",
                f"{lr['MAE']:.2f} MW"
            )
            st.caption(
                "Average absolute error on the held-out test set."
            )

        with col3:
            st.metric(
                "MAE advantage over CatBoost",
                f"{difference:.2f} MW"
            )
            st.caption(
                "A small difference on the test set."
            )

    st.markdown("""
    **Main findings**

    - Linear Regression achieved the lowest validation MAE and was
      selected as the primary model.
    - It also achieved the lowest MAE and RMSE on the held-out test set.
    - CatBoost performed substantially worse during validation, but its
      test MAE was close to Linear Regression.
    - Persistence remained competitive, showing that current generation
      readings are useful for short-term forecasting.
    - The results demonstrate that a more complex algorithm does not
      necessarily produce better predictions for every dataset.
    """)

    gap()

    # =========================================================
    # 02. VALIDATION RESULTS
    # =========================================================
    st.subheader("02 · Validation results interpretation")

    st.write(
        "The validation dataset was used to compare the approaches "
        "and support model selection before the final test evaluation."
    )

    validation_rows = []

    for name in model_order:
        if name in validation_metrics:
            values = validation_metrics[name]

            validation_rows.append({
                "Approach": name,
                "MAE (MW)": values["MAE"],
                "RMSE (MW)": values["RMSE"],
                "R²": values["R²"]
            })

    validation_df = pd.DataFrame(validation_rows)

    st.dataframe(
        validation_df.style.format({
            "MAE (MW)": "{:.2f}",
            "RMSE (MW)": "{:.2f}",
            "R²": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    small_gap()

    # Validation MAE chart
    fig = px.bar(
        validation_df,
        x="Approach",
        y="MAE (MW)",
        color="Approach",
        title="Validation MAE comparison",
        text="MAE (MW)"
    )

    fig.update_traces(
        texttemplate="%{text:.2f} MW",
        textposition="outside"
    )

    fig.update_layout(
        height=410,
        showlegend=False,
        margin=dict(l=40, r=35, t=75, b=100),
        xaxis_title="Approach",
        yaxis_title="Mean absolute error (MW)"
    )

    st.plotly_chart(
        chart_layout(fig, 410),
        use_container_width=True,
        key="findings_validation_mae"
    )

    st.markdown("""
    **Interpretation**

    Linear Regression achieved a validation MAE of approximately
    29.82 MW, making it the strongest approach during model selection.

    Persistence achieved 31.38 MW, which was close to Linear Regression.
    This indicates that carrying the current total forward provides a
    useful reference for the next interval.

    CatBoost recorded a much higher validation MAE of 55.85 MW.
    Its RMSE was also higher, indicating that its prediction errors
    were larger overall and that larger errors had a stronger effect
    on the RMSE.

    Based on these validation results, selecting Linear Regression
    was reasonable.
    """)

    gap()

    # =========================================================
    # 03. TEST RESULTS AND FIVE METRICS
    # =========================================================
    st.subheader("03 · Test results interpretation")

    st.write(
        "The final test set contains 15,622 chronological records "
        "that were not used for model training or model selection. "
        "The following results are calculated from these test predictions."
    )

    test_rows = []

    for name in model_names:
        values = test_metrics[name]

        test_rows.append({
            "Approach": name,
            "MAE (MW)": values["MAE"],
            "RMSE (MW)": values["RMSE"],
            "R²": values["R²"],
            "MAPE (%)": values["MAPE"],
            "Max Error (MW)": values["Max Error"]
        })

    test_df = pd.DataFrame(test_rows)

    st.dataframe(
        test_df.style.format({
            "MAE (MW)": "{:.2f}",
            "RMSE (MW)": "{:.2f}",
            "R²": "{:.4f}",
            "MAPE (%)": "{:.2f}%",
            "Max Error (MW)": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    small_gap()

    st.caption(
        "Lower MAE, RMSE, MAPE and Max Error are preferable. "
        "Higher R² is preferable. MAPE excludes records where "
        "the actual generation total is zero."
    )

    # Five metrics explained individually
    st.markdown("#### What do the five metrics tell us?")

    metric_explanations = [
        (
            "MAE — Average prediction error",
            "MAE measures the average absolute difference between "
            "actual and predicted generation. Linear Regression "
            "achieved the lowest test MAE, indicating the smallest "
            "average absolute prediction error."
        ),
        (
            "RMSE — Effect of larger errors",
            "RMSE gives more influence to larger prediction errors. "
            "Linear Regression achieved the lowest test RMSE. "
            "CatBoost's higher RMSE compared with its MAE suggests "
            "that larger errors had a greater effect on its result."
        ),
        (
            "R² — Explained variation",
            "All three approaches achieved R² values above 0.98. "
            "This indicates that their predictions explained a large "
            "proportion of the variation in the test-set generation "
            "totals. A high R² does not mean every individual prediction "
            "is close to the actual value."
        ),
        (
            "MAPE — Percentage prediction error",
            "MAPE expresses the average absolute prediction error "
            "relative to the actual generation total. It helps interpret "
            "the size of errors proportionally rather than only in MW. "
            "The lowest value indicates the best average percentage "
            "accuracy among the compared approaches."
        ),
        (
            "Max Error — Largest individual error",
            "Maximum absolute error identifies the single largest "
            "difference between an actual and predicted test value. "
            "It helps reveal an unusually inaccurate prediction that "
            "may not be obvious from average metrics."
        )
    ]

    for heading, explanation in metric_explanations:
        with st.expander(heading, expanded=True):
            st.write(explanation)

    gap()

    # MAE and RMSE comparison chart
    st.markdown("#### Average error comparison")

    error_df = test_df.melt(
        id_vars=["Approach"],
        value_vars=["MAE (MW)", "RMSE (MW)"],
        var_name="Metric",
        value_name="Error (MW)"
    )

    fig = px.bar(
        error_df,
        x="Approach",
        y="Error (MW)",
        color="Metric",
        barmode="group",
        title="Test MAE and RMSE comparison"
    )

    fig.update_layout(
        height=430,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.27,
            xanchor="center",
            x=0.5
        ),
        margin=dict(l=45, r=30, t=75, b=120),
        xaxis_title="Approach",
        yaxis_title="Error (MW)"
    )

    st.plotly_chart(
        chart_layout(fig, 430),
        use_container_width=True,
        key="findings_test_error"
    )

    # MAPE comparison
    st.markdown("#### Percentage error comparison")

    fig = px.bar(
        test_df,
        x="Approach",
        y="MAPE (%)",
        color="Approach",
        title="Test MAPE comparison",
        text="MAPE (%)"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        height=410,
        showlegend=False,
        margin=dict(l=45, r=30, t=75, b=100),
        xaxis_title="Approach",
        yaxis_title="Mean absolute percentage error (%)"
    )

    st.plotly_chart(
        chart_layout(fig, 410),
        use_container_width=True,
        key="findings_test_mape"
    )

    # Max error comparison
    st.markdown("#### Largest individual error comparison")

    fig = px.bar(
        test_df,
        x="Approach",
        y="Max Error (MW)",
        color="Approach",
        title="Maximum absolute test error",
        text="Max Error (MW)"
    )

    fig.update_traces(
        texttemplate="%{text:.2f} MW",
        textposition="outside"
    )

    fig.update_layout(
        height=410,
        showlegend=False,
        margin=dict(l=45, r=30, t=75, b=100),
        xaxis_title="Approach",
        yaxis_title="Maximum absolute error (MW)"
    )

    st.plotly_chart(
        chart_layout(fig, 410),
        use_container_width=True,
        key="findings_test_max_error"
    )

    # R2 comparison
    st.markdown("#### Explained variation comparison")

    fig = px.bar(
        test_df,
        x="Approach",
        y="R²",
        color="Approach",
        title="Test R² comparison",
        text="R²"
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        height=410,
        showlegend=False,
        margin=dict(l=45, r=30, t=75, b=100),
        xaxis_title="Approach",
        yaxis_title="R²"
    )

    st.plotly_chart(
        chart_layout(fig, 410),
        use_container_width=True,
        key="findings_test_r2"
    )

    gap()

    # =========================================================
    # 04. VALIDATION VS TEST
    # =========================================================
    st.subheader("04 · Validation vs test performance")

    st.write(
        "Comparing validation and test performance helps us understand "
        "whether an approach maintained similar accuracy when evaluated "
        "on a later, unseen period."
    )

    performance_rows = []

    for name in model_order:
        if name in validation_metrics and name in test_metrics:
            performance_rows.append({
                "Approach": name,
                "Validation MAE": validation_metrics[name]["MAE"],
                "Test MAE": test_metrics[name]["MAE"]
            })

    performance_df = pd.DataFrame(performance_rows)

    performance_long = performance_df.melt(
        id_vars=["Approach"],
        value_vars=["Validation MAE", "Test MAE"],
        var_name="Evaluation stage",
        value_name="MAE (MW)"
    )

    fig = px.bar(
        performance_long,
        x="Approach",
        y="MAE (MW)",
        color="Evaluation stage",
        barmode="group",
        title="Validation and test MAE comparison"
    )

    fig.update_layout(
        height=430,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.27,
            xanchor="center",
            x=0.5
        ),
        margin=dict(l=45, r=30, t=75, b=120),
        xaxis_title="Approach",
        yaxis_title="MAE (MW)"
    )

    st.plotly_chart(
        chart_layout(fig, 430),
        use_container_width=True,
        key="findings_validation_test"
    )

    st.markdown("#### Interpretation of the changes")

    for name in model_names:
        if name not in validation_metrics:
            continue

        validation_mae = validation_metrics[name]["MAE"]
        test_mae = test_metrics[name]["MAE"]

        change = test_mae - validation_mae

        if change > 0:
            direction = "increased"
        elif change < 0:
            direction = "decreased"
        else:
            direction = "remained unchanged"

        st.markdown(
            f"**{name}:** MAE {direction} from "
            f"{validation_mae:.2f} MW to {test_mae:.2f} MW "
            f"(change of {change:+.2f} MW)."
        )

    st.write(
        "Linear Regression and Persistence experienced higher MAE "
        "on the test period than on validation. CatBoost's test MAE "
        "was considerably lower than its validation MAE. This shows "
        "that performance differed between the two chronological "
        "periods. Differences in the generation patterns may contribute "
        "to this behaviour, but further period-level analysis would be "
        "needed to establish the reason."
    )

    st.info(
        "A difference between validation and test results does not "
        "automatically prove overfitting or underfitting. It indicates "
        "that performance varied between the evaluation periods."
    )

    gap()

    # =========================================================
    # 05. DATASET BEHAVIOUR
    # =========================================================
    st.subheader("05 · Understanding the dataset's behaviour")

    st.write(
        "The forecasting task uses current generation readings from "
        "eight sources together with three time-related features. "
        "The results provide useful evidence about how these inputs "
        "support next-interval prediction."
    )

    st.markdown("""
    **Short-term generation continuity**

    The Persistence baseline achieved a test MAE of approximately
    35.89 MW. This is relatively close to the Linear Regression result.
    It suggests that the current generation total provides useful
    information about the next 15-minute total.

    This is consistent with short-term continuity: generation often
    does not need to change dramatically between adjacent intervals.
    However, the results alone do not prove that every interval follows
    this behaviour.

    **Contribution of multiple generation sources**

    The input readings represent eight generation sources. Together,
    they provide information about the current generation level and
    allow the models to estimate the next total.

    The models do not need to forecast each source separately because
    the target is the combined next-interval generation total.

    **Time-related information**

    Hour, day of week and weekend status provide basic information
    about when the reading was recorded. These features allow the
    models to use time-related patterns, although they do not represent
    all factors that influence electricity generation.

    **Short forecasting horizon**

    Predicting the next 15-minute interval is a short-horizon task.
    Current generation readings can therefore be useful predictors.
    The same results should not be assumed to apply to hourly,
    daily or longer-term forecasting.
    """)

    if models and "CatBoost" in models:
        st.markdown("#### CatBoost feature importance")

        st.write(
            "Feature importance can provide additional insight into "
            "which inputs CatBoost relied on most. It describes the "
            "model's internal use of features, not proof of a causal "
            "relationship with electricity generation."
        )

        try:
            importance = models["CatBoost"].get_feature_importance()

            importance_df = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Importance": importance
            }).sort_values(
                "Importance", ascending=True
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="CatBoost feature importance"
            )

            fig.update_layout(
                height=450,
                showlegend=False,
                margin=dict(l=45, r=30, t=75, b=65),
                xaxis_title="Feature importance",
                yaxis_title="Input feature"
            )

            st.plotly_chart(
                chart_layout(fig, 450),
                use_container_width=True,
                key="findings_catboost_importance"
            )

        except Exception as exc:
            st.info(
                f"CatBoost feature importance unavailable: {exc}"
            )

    gap()

    # =========================================================
    # 06. WHY LINEAR REGRESSION OUTPERFORMED CATBOOST
    # =========================================================
    st.subheader("06 · Why did Linear Regression outperform CatBoost?")

    st.write(
        "CatBoost is a more complex algorithm than Linear Regression. "
        "However, algorithm complexity does not guarantee better "
        "prediction accuracy. The results need to be interpreted "
        "in the context of this particular dataset and task."
    )

    st.markdown("""
    **1. The short forecasting horizon**

    The target is the next 15-minute generation total. For this
    short interval, the current generation readings may already
    contain much of the information needed to estimate the next total.

    **2. The available input features**

    The experiment uses eight current generation-source readings
    and three time-related features. These provide useful information,
    but do not include weather, demand, outages or fuel constraints.

    CatBoost can learn more complicated relationships, but its
    additional flexibility may not provide an advantage when the
    available inputs do not contain enough information to support
    those relationships.

    **3. The measured test performance**

    Linear Regression achieved a test MAE of 34.51 MW, compared with
    34.78 MW for CatBoost. The difference is small.

    However, Linear Regression's test RMSE was 44.99 MW, compared
    with CatBoost's 48.48 MW. This indicates that CatBoost had a
    higher squared-error average, giving more influence to its
    larger prediction errors.

    **4. Validation and test behaviour**

    CatBoost's validation MAE was 55.85 MW, while its test MAE
    was 34.78 MW. This substantial change indicates that its
    performance was different across the two periods.

    We cannot identify the exact cause from the aggregate metrics
    alone. Differences in the distribution of generation values,
    source contributions or operating patterns could be investigated
    to understand this further.
    """)

    st.success(
        "Finding: For the current features and 15-minute forecasting "
        "task, Linear Regression achieved slightly better test "
        "performance than CatBoost. This is an experimental finding, "
        "not proof that Linear Regression is always the better algorithm."
    )

    gap()

    # =========================================================
    # 07. MODEL SUITABILITY
    # =========================================================
    st.subheader("07 · Where is each approach useful?")

    st.write(
        "The three approaches have different roles in the forecasting "
        "experiment. Their suitability depends on the forecasting "
        "task, available inputs and required level of complexity."
    )

    with st.container(border=True):
        st.markdown("#### Linear Regression")

        st.caption("Selected primary model")

        st.markdown("""
        **Useful for**
        - Short-horizon forecasting with the current generation readings.
        - Applications that benefit from a relatively simple model.
        - Producing predictions efficiently using the current 11 features.

        **Less suitable for**
        - Situations where complex non-linear relationships are essential.
        - Sudden changes that cannot be anticipated from the available inputs.
        - Forecasting tasks requiring information that is not included in
          the training features.
        """)

    small_gap()

    with st.container(border=True):
        st.markdown("#### CatBoost")

        st.caption("Non-linear comparison model")

        st.markdown("""
        **Useful for**
        - Exploring more complex relationships between input features.
        - Tasks where non-linear patterns may improve prediction accuracy.
        - Investigating feature importance within a tree-based model.

        **Less suitable for**
        - Being selected solely because it is more advanced.
        - This particular experiment, where it did not outperform
          Linear Regression on the test metrics.
        - Situations where additional model complexity does not
          provide a measurable benefit.
        """)

    small_gap()

    with st.container(border=True):
        st.markdown("#### Persistence")

        st.caption("Reference baseline — not a trained ML model")

        st.markdown("""
        **Useful for**
        - Providing a simple reference for next-interval forecasting.
        - Checking whether machine learning improves on carrying
          the current generation total forward.
        - Establishing a minimum comparison point for the experiment.

        **Less suitable for**
        - Longer forecasting horizons.
        - Situations involving substantial or sudden generation changes.
        - Applications requiring the model to learn relationships
          from multiple input features.
        """)

    gap()

    # =========================================================
    # 08. LIMITATIONS
    # =========================================================
    st.subheader("08 · Limitations and practical considerations")

    limitations = [
        (
            "Dependence on input readings",
            "The prediction depends on the availability and accuracy "
            "of the eight current generation-source readings. "
            "Incorrect or missing readings can affect the output."
        ),
        (
            "Limited external information",
            "Weather conditions, electricity demand, planned outages "
            "and fuel constraints are not included as model inputs."
        ),
        (
            "Forecasting horizon",
            "The models were evaluated for the next 15-minute interval. "
            "Their measured performance should not be assumed to apply "
            "to longer forecasting horizons."
        ),
        (
            "Historical evaluation",
            "The test results describe performance on the available "
            "historical test period. They do not guarantee future "
            "operational performance."
        ),
        (
            "Individual prediction errors",
            "Strong average metrics do not mean every prediction is "
            "accurate. Maximum error is important for identifying "
            "the largest individual mistakes."
        ),
        (
            "Future input availability",
            "Selecting a future timestamp alone cannot provide future "
            "generation-source readings. The application requires "
            "the relevant input readings to produce an estimate."
        )
    ]

    for heading, description in limitations:
        with st.expander(heading):
            st.write(description)

    gap()

    # =========================================================
    # 09. CONCLUSION
    # =========================================================
    st.subheader("09 · Final conclusion")

    st.markdown("""
    The experiment demonstrates a data-driven approach to forecasting
    the next 15-minute total electricity generation using Sri Lankan
    generation data.

    Among the evaluated approaches, Linear Regression achieved the
    strongest overall test performance based on MAE and RMSE, while
    also recording a high R² value. It was therefore retained as the
    primary model for the current forecasting application.

    CatBoost provided a more complex, non-linear comparison, but its
    additional modelling capability did not result in better test
    performance with the available features. Persistence provided
    an important reference, demonstrating the usefulness of current
    generation information for short-term prediction.

    The findings show that a relatively simple model can be effective
    for this particular forecasting task. However, prediction quality
    remains dependent on the input data, the historical patterns
    represented in the dataset and the short forecasting horizon.

    The application should therefore be understood as a next-interval
    generation forecasting tool, not as a complete electricity-system
    dispatch, demand forecasting or long-term generation planning system.
    """)

    gap()

    st.caption(
        "Sri Lanka Electricity Generation Forecasting · "
        "Local academic project application · "
        "15-minute next-interval estimate"
    )


# Top navigation: a horizontal radio creates a compact, app-like navigation bar.
pages = [
    "Forecasting Application",
    "Project Overview",
    "Dataset & Data Preparation",
    "Model Development",
    "Model Evaluation",
    "Discussion & Findings",
]
selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

df = load_dataset()
metadata = load_metadata()
models = {}
model_error = None
try:
    models = load_models()
except Exception as exc:
    model_error = str(exc)

if model_error:
    st.warning(f"One or more models could not be loaded: {model_error}")

if selected_page == "Forecasting Application":
    forecasting_page(df, models, metadata)
elif selected_page == "Project Overview":
    overview_page(df, metadata)
elif selected_page == "Dataset & Data Preparation":
    dataset_page(df)
elif selected_page == "Model Development":
    model_development_page(metadata)
elif selected_page == "Model Evaluation":
    model_evaluation_page(df, models)
else:
    discussion_findings_page(df, models)

st.markdown("""
<hr>
<div class="small-muted">Sri Lanka Electricity Generation Forecasting · Local academic project application · 15-minute next-interval estimate</div>
""", unsafe_allow_html=True)
