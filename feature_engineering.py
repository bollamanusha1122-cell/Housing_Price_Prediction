import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("housing_cleaned.csv")

# Feature Engineering
df["rooms_per_household"] = (
    df["total_rooms"] / df["households"]
)

df["bedrooms_per_room"] = (
    df["total_bedrooms"] / df["total_rooms"]
)

df["population_per_household"] = (
    df["population"] / df["households"]
)

print("New Features Created Successfully!")

# Display new dataset shape
print("\nDataset Shape:", df.shape)

# Correlation Heatmap
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("California Housing Correlation Heatmap")
plt.tight_layout()

plt.savefig("correlation_heatmap.png")
plt.show()

# Save engineered dataset
df.to_csv("housing_feature_engineered.csv", index=False)

print("\nFeature Engineering Completed Successfully!")
print("Correlation heatmap saved!")
print("Engineered dataset saved!")