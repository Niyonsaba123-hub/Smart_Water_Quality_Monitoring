
import pandas as pd
from pathlib import Path

# Locate and load original dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "train.csv"

data = pd.read_csv(file_path)

print("ORIGINAL DATASET:", data.shape)

# Step 1: Remove exact duplicate rows
data = data.drop_duplicates()

print("AFTER REMOVING DUPLICATES:", data.shape)

# Step 2: Identify invalid measurements
invalid_ph = (data["pH"] < 0) | (data["pH"] > 14)
invalid_ammonia = data["Ammonia"] < 0

print("\nINVALID pH RECORDS:", invalid_ph.sum())
print("NEGATIVE AMMONIA RECORDS:", invalid_ammonia.sum())

# Step 3: Mark invalid measurements as missing
data.loc[invalid_ph, "pH"] = pd.NA
data.loc[invalid_ammonia, "Ammonia"] = pd.NA

# Step 4: Select measurement features and target
features = [
    "DO",
    "Ammonia",
    "Hardness",
    "Temp",
    "Alkalinity",
    "Conductivity",
    "BOD",
    "Color",
    "orthophosphate",
    "pH"
]

target = "CCME_Class"

# Step 5: Remove records with missing selected measurements
data = data.dropna(subset=features + [target])

# Step 6: Save cleaned dataset
output_path = project_folder / "datasets" / "cleaned_water_quality.csv"
data.to_csv(output_path, index=False)

print("\nCLEANING COMPLETED!")
print("FINAL DATASET SIZE:", data.shape)
print("SAVED TO:", output_path)
