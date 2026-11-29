
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
data = pd.read_csv(
    project_folder / "datasets" / "cleaned_water_quality.csv"
)

# Select input measurements
features = [
    "DO", "Ammonia", "Hardness", "Temp",
    "Alkalinity", "Conductivity", "BOD",
    "Color", "orthophosphate", "pH"
]

X = data[features]
y = data["CCME_Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training model. Please wait...")
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL TRAINING COMPLETED!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))
# Create models folder
models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

# Save trained model
model_path = models_folder / "water_quality_model.pkl"
joblib.dump(model, model_path)

# Save feature names
features_path = models_folder / "feature_columns.pkl"
joblib.dump(features, features_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Model location:", model_path)
print("Features location:", features_path)