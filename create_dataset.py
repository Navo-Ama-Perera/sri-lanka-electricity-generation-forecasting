
import pandas as pd

INPUT_PATH = (
    "data/final_dataset/"
    "Sri_Lanka_Electricity_Generation_15Min_2022_2024.csv"
)

OUTPUT_PATH = (
    "data/final_dataset/"
    "Sri_Lanka_Electricity_Generation_ML_Ready.csv"
)

# Load modelling dataset
df = pd.read_csv(INPUT_PATH, parse_dates=["Datetime"])

# Define the 12 input features
features = [
    "Coal_MW",
    "Oil_CEB_MW",
    "Oil_IPP_MW",
    "Major_Hydro_MW",
    "Wind_MW",
    "Solar_MW",
    "Biomass_MW",
    "Mini_Hydro_MW",
    "Hour",
    "Day_Of_Week",
    "Is_Weekend",
    "Previous_Interval_Total_MW",
]

target = "Next_Interval_Total_MW"

# Keep only required columns
ml_df = df[["Datetime"] + features + [target]].copy()

# Remove records without a valid previous interval
before = len(ml_df)

ml_df = ml_df.dropna(
    subset=features + [target]
).copy()

removed = before - len(ml_df)

# Sort chronologically
ml_df = ml_df.sort_values("Datetime").reset_index(drop=True)

# Save ML-ready dataset
ml_df.to_csv(OUTPUT_PATH, index=False)

# Display summary
print("=" * 60)
print("ML-READY DATASET CREATED")
print("=" * 60)

print("Original modelling records:", before)
print("Records removed:", removed)
print("Final ML-ready records:", len(ml_df))
print("Number of input features:", len(features))
print("Target:", target)
print("Number of columns:", len(ml_df.columns))

print("\nMissing values:")
print(ml_df.isna().sum())

print("\nRecords by year:")
print(ml_df.groupby(ml_df["Datetime"].dt.year).size())

print("\nSaved to:", OUTPUT_PATH)
