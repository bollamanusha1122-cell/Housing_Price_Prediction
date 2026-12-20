import pandas as pd

# Load the dataset
df = pd.read_csv("housing.csv")

# Display first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Display last five rows
print("\nLAST FIVE ROWS:")
print(df.tail())

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Data types
print("\nDATA TYPES:")
print(df.dtypes)

print("\nDATA INSPECTION COMPLETED SUCCESSFULLY!")