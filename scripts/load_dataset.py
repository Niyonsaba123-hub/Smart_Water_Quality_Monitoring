
import pandas as pd

# Load our water-quality dataset
data = pd.read_csv("datasets/train.csv")

# Display the first five records
print("FIRST FIVE RECORDS:")
print(data.head())

# Display dataset dimensions
print("\nDATASET SIZE:")
print(data.shape)

# Display column names
print("\nDATASET COLUMNS:")
print(data.columns.tolist())

# Display dataset information
print("\nDATASET INFORMATION:")
data.info()

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())
