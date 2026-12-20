import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# Load dataset
df = pd.read_csv("housing_feature_engineered.csv")

X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train best Ridge model
ridge_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

grid.fit(X_train, y_train)

# Predictions
best_model = grid.best_estimator_
predictions = best_model.predict(X_test)

residuals = y_test - predictions

# Actual vs Predicted Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.4)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual House Values")
plt.ylabel("Predicted House Values")
plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# Residual Distribution
plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True)

plt.xlabel("Residual Errors")
plt.title("Residual Error Distribution")

plt.tight_layout()
plt.savefig("residual_distribution.png")
plt.show()

# Residual Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(predictions, residuals, alpha=0.4)
plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted House Values")
plt.ylabel("Residual Errors")
plt.title("Residual Error Scatter Plot")

plt.tight_layout()
plt.savefig("residual_scatter.png")
plt.show()

print("Best Ridge Alpha:", grid.best_params_)
print("All Visualization Plots Generated Successfully!")