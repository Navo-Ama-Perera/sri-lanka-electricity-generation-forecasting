"""Shared constants for the Sri Lanka electricity forecasting frontend.

The main Streamlit app currently keeps its UI and loading functions in app.py.
This module is provided for future separation of reusable helpers.
"""

SOURCE_COLUMNS = [
    "Coal_MW", "Oil_CEB_MW", "Oil_IPP_MW", "Major_Hydro_MW",
    "Wind_MW", "Solar_MW", "Biomass_MW", "Mini_Hydro_MW",
]

FEATURE_COLUMNS = SOURCE_COLUMNS + ["Hour", "Day_Of_Week", "Is_Weekend"]
TARGET_COLUMN = "Next_Interval_Total_MW"
