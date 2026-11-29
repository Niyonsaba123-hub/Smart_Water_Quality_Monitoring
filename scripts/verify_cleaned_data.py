
import pandas as pd
from pathlib import Path

# Locate cleaned dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "cleaned_water_quality.csv"

data = pd.read_csv(file_path)

print("CLEANED DATASET:")
print(data.shape)

print("\nMISSING VALUES:")
print(data.isnull().sum())

print("\nCCME CLASS DISTRIBUTION:")
print(data["CCME_Class"].value_counts())

print("\nFIRST FIVE RECORDS:")
print(data.head())
