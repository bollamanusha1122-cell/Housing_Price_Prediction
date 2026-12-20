import pandas as pd

# Load dataset
df = pd.read_csv("housing.csv")

print("Original Dataset Shape:", df.shape)

# Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Handle missing values
numeric_columns = df.select_dtypes(include=["number"]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

categorical_columns = df.select_dtypes(include=["object"]).columns

for column in categorical_columns:
    df[column] = df[column].fillna(df[column].mode()[0])

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicate Records:", df.duplicated().sum())

# Display cleaned dataset
print("\nCleaned Dataset Shape:", df.shape)
print("\nFirst Five Rows:")
print(df.head())

# Save cleaned dataset
df.to_csv("housing_cleaned.csv", index=False)

print("\nData Preprocessing Completed Successfully!")
print("Cleaned dataset saved as housing_cleaned.csv")