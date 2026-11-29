
import joblib
import pandas as pd
from pathlib import Path

# Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# Load trained model and features
model = joblib.load(
    project_folder / "models" / "water_quality_model.pkl"
)

features = joblib.load(
    project_folder / "models" / "feature_columns.pkl"
)

print("\nWATER QUALITY PREDICTION SYSTEM")
print("--------------------------------")

# Collect measurements
measurements = {}

for feature in features:
    while True:
        try:
            value = float(input(f"Enter {feature}: "))
            measurements[feature] = value
            break
        except ValueError:
            print("Please enter a valid number.")

# Prepare input
input_data = pd.DataFrame([measurements], columns=features)

# Predict category
prediction = model.predict(input_data)[0]

# Calculate probabilities
probabilities = model.predict_proba(input_data)[0]

# Display results
print("\nPREDICTION RESULT")
print("-----------------")
print("Predicted Category:", prediction)

print("\nMODEL PROBABILITIES:")

for category, probability in zip(
    model.classes_, probabilities
):
    print(f"{category}: {probability * 100:.2f}%")

print("\nPREDICTION COMPLETED!")
