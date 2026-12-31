
import pandas as pd
import numpy as np

MASTER_PATH = "data/final_dataset/Master_Electricity_Dataset.csv"

MODEL_PATH = (
    "data/final_dataset/"
    "Sri_Lanka_Electricity_Generation_15Min_2022_2025.csv"
)

source_columns = [
    "Coal_MW",
    "Oil_CEB_MW",
    "Oil_IPP_MW",
    "Major_Hydro_MW",
    "Wind_MW",
    "Solar_MW",
    "Biomass_MW",
    "Mini_Hydro_MW",
]

master = pd.read_csv(MASTER_PATH, parse_dates=["Datetime"])
model = pd.read_csv(MODEL_PATH, parse_dates=["Datetime"])

master = master.sort_values("Datetime").reset_index(drop=True)
model = model.sort_values("Datetime").reset_index(drop=True)

print("=" * 65)
print("FULL DATASET VALIDATION")
print("=" * 65)

# 1. SOURCE SUM VALIDATION - MASTER

source_sum = master[source_columns].sum(axis=1)

source_errors = ~np.isclose(
    source_sum,
    master["Calculated_Total_Generation_MW"],
    atol=0.001
)

print("\n1. SOURCE SUM VALIDATION")
print("Records checked:", len(master))
print("Incorrect calculated totals:", source_errors.sum())

# Create timestamp-to-total lookup from master
total_lookup = master.set_index("Datetime")[
    "Calculated_Total_Generation_MW"
]

# 2. NEXT-INTERVAL TARGET VALIDATION - MODELLING DATASET

expected_next_time = model["Datetime"] + pd.Timedelta(minutes=15)
expected_next_value = expected_next_time.map(total_lookup)

valid_target = model["Next_Interval_Total_MW"].notna()

target_errors = ~np.isclose(
    model.loc[valid_target, "Next_Interval_Total_MW"],
    expected_next_value.loc[valid_target],
    atol=0.001
)

print("\n2. NEXT-INTERVAL TARGET VALIDATION")
print("Records checked:", len(model))
print("Valid targets:", valid_target.sum())
print("Incorrect targets:", target_errors.sum())
print("Missing targets:", (~valid_target).sum())

# 3. PREVIOUS-INTERVAL FEATURE VALIDATION

expected_previous_time = (
    model["Datetime"] - pd.Timedelta(minutes=15)
)

expected_previous_value = expected_previous_time.map(total_lookup)

valid_previous = model["Previous_Interval_Total_MW"].notna()

previous_errors = ~np.isclose(
    model.loc[valid_previous, "Previous_Interval_Total_MW"],
    expected_previous_value.loc[valid_previous],
    atol=0.001
)

print("\n3. PREVIOUS-INTERVAL VALIDATION")
print("Valid previous values:", valid_previous.sum())
print("Incorrect previous values:", previous_errors.sum())
print("Missing previous values:", (~valid_previous).sum())

# 4. TIMESTAMP VALIDATION

print("\n4. TIMESTAMP VALIDATION")
print("Master duplicate timestamps:", master["Datetime"].duplicated().sum())
print("Modelling duplicate timestamps:", model["Datetime"].duplicated().sum())

# 5. REPORTED TOTAL COMPARISON

difference = (
    master["Calculated_Total_Generation_MW"]
    - master["Reported_Total_MW"]
).abs()

print("\n5. SOURCE VS REPORTED TOTALS")
print("Mean absolute difference:", round(difference.mean(), 3), "MW")
print("Maximum absolute difference:", round(difference.max(), 3), "MW")
print("Differences above 10 MW:", (difference > 10).sum())

# 6. FINAL SUMMARY

master_duplicates = master["Datetime"].duplicated().sum()
model_duplicates = model["Datetime"].duplicated().sum()

print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)

print("Source sum errors:", source_errors.sum())
print("Next-target errors:", target_errors.sum())
print("Previous-feature errors:", previous_errors.sum())
print("Master duplicate timestamps:", master_duplicates)
print("Modelling duplicate timestamps:", model_duplicates)

if (
    source_errors.sum() == 0
    and target_errors.sum() == 0
    and previous_errors.sum() == 0
    and master_duplicates == 0
    and model_duplicates == 0
):
    print("\nRESULT: ALL CHECKS PASSED")
else:
    print("\nRESULT: SOME CHECKS NEED INVESTIGATION")
