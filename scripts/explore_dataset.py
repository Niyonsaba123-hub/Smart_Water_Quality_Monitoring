
import pandas as pd
from pathlib import Path

# Locate the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "train.csv"

# Load dataset
data = pd.read_csv(file_path)

# Display CCME categories
print("CCME WATER QUALITY CATEGORIES:")
print(data["CCME_Class"].value_counts())

# Display basic statistics
print("\nWATER QUALITY STATISTICS:")
print(data[[
    "DO", "Ammonia", "Hardness",
    "Temp", "Conductivity", "pH"
]].describe())
