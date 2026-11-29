
import pandas as pd
from pathlib import Path

# Load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "train.csv"

data = pd.read_csv(file_path)

# Check unusual pH values
print("SUSPICIOUS pH RECORDS:")
print(data[(data["pH"] < 0) | (data["pH"] > 14)][["pH"]].head(10))

# Check negative ammonia
print("\nNEGATIVE AMMONIA RECORDS:")
print(data[data["Ammonia"] < 0][["Ammonia"]].head(10))

# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# Check target categories
print("\nCCME CLASS DISTRIBUTION:")
print(data["CCME_Class"].value_counts())
