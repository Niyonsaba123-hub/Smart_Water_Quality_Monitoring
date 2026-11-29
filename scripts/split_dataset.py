
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Locate the cleaned dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "cleaned_water_quality.csv"

# 2. Load dataset
data = pd.read_csv(file_path)

# 3. Select input features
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

# 4. Select target
X = data[features]
y = data["CCME_Class"]

# 5. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Display results
print("DATASET SPLITTING COMPLETED!")

print("\nORIGINAL DATASET:", data.shape)
print("TRAINING FEATURES:", X_train.shape)
print("TESTING FEATURES:", X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nINPUT FEATURES:")
print(features)

print("\nTARGET:")
print("CCME_Class")

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Locate the cleaned dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "cleaned_water_quality.csv"

# 2. Load dataset
data = pd.read_csv(file_path)

# 3. Select input features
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

# 4. Select target
X = data[features]
y = data["CCME_Class"]

# 5. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Display results
print("DATASET SPLITTING COMPLETED!")

print("\nORIGINAL DATASET:", data.shape)
print("TRAINING FEATURES:", X_train.shape)
print("TESTING FEATURES:", X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nINPUT FEATURES:")
print(features)

print("\nTARGET:")
print("CCME_Class")
