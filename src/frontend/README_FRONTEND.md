# Sri Lanka Electricity Generation Forecasting — Frontend

This folder contains a local Streamlit application for the existing forecasting project.

## 1. Copy into your existing project

Extract the `frontend` folder into the root of:

`Sri-Lanka-Electricity-Generation-Forecasting`

Do not replace your existing `data`, `notebooks`, `reports`, `src`, `README.md` or dataset files.

Expected relevant paths:

```text
Sri-Lanka-Electricity-Generation-Forecasting/
├── data/
│   └── final_dataset/
│       └── Sri_Lanka_Electricity_Generation_15Min_2022_2025.csv
├── reports/
│   └── model_results/
│       ├── models/
│       │   ├── linear_regression_model.joblib
│       │   └── catboost_model.cbm
│       ├── reports/
│       │   └── model_metadata.json
│       └── tables/
│           ├── model_comparison_test.csv
│           └── test_predictions.csv
└── frontend/
    ├── app.py
    ├── utils.py
    └── .streamlit/
        └── config.toml
```

## 2. Install frontend dependencies

Activate your existing `.venv312` environment, then run from the project root:

```powershell
pip install -r frontend/requirements-frontend.txt
```

If you prefer not to maintain a separate requirements file, add these direct dependencies to your existing root `requirements.txt`. Do not overwrite your existing requirements.

## 3. Run the app

From the project root:

```powershell
streamlit run frontend/app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## 4. Application pages

1. Forecasting Application — enter eight generation readings and a reference date/time to estimate total generation at the next 15-minute interval.
2. Project Overview — objective, workflow and scope.
3. Dataset & Data Preparation — dataset summary, preview, missing-value check and generation charts.
4. Model Development — features, chronological split and model descriptions.
5. Model Evaluation — saved test metrics, prediction diagnostics, CatBoost feature importance and optional SHAP summary.
6. Discussion & Findings — interpretation, limitations and conclusion.

## 5. Important forecasting interpretation

The eight generation values must be readings known at the selected reference time. The selected date/time is used to derive `Hour`, `Day_Of_Week` and `Is_Weekend`. The application predicts the next interval (reference time + 15 minutes).

A future date/time alone cannot provide future source readings. Do not enter arbitrary future timestamps with invented source values and interpret them as an operational forecast.

## 6. Model and dataset paths

The app expects the exact dataset and model locations shown above. If your folder names differ, update the path constants near the top of `app.py`.

The app uses the 11-feature model configuration:
- Eight generation-source values
- Hour
- Day of week
- Weekend indicator

It does not pass `Previous_Interval_Total_MW` into either model.

## 7. Notes

- The saved test metrics shown in the evaluation page are from the 11-feature experiment.
- The test-prediction chart attempts to recognize common actual/prediction column names in `test_predictions.csv`. If your CSV uses different names, the app displays the raw rows instead of fabricating a chart.
- SHAP is optional at runtime and is calculated only when you press its button.
- This is a local academic demonstration, not a live connection to the national grid or PUCSL.
