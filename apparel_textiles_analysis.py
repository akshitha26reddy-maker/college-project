import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------
# 1. Create / Load Apparel & Textiles Dataset
# ---------------------------------------------------

data = {
    "Product": [
        "T-Shirt", "Jeans", "Dress", "Jacket", "Shirt",
        "Saree", "Kurti", "Hoodie", "Skirt", "Shorts",
        "Sweater", "Top", "Track Pants", "Blazer", "Leggings"
    ],

    "Category": [
        "Casual", "Denim", "Women", "Outerwear", "Formal",
        "Traditional", "Ethnic", "Casual", "Women", "Casual",
        "Winter", "Women", "Sports", "Formal", "Sports"
    ],

    "Material": [
        "Cotton", "Denim", "Polyester", "Wool", "Cotton",
        "Silk", "Cotton", "Fleece", "Polyester", "Cotton",
        "Wool", "Cotton", "Polyester", "Wool", "Cotton"
    ],

    "Price": [
        599, 1499, 1299, 2499, 899,
        1999, 799, 1599, 999, 699,
        1899, 749, 1199, 2999, 649
    ],

    "Quantity_Sold": [
        450, 280, 220, 120, 350,
        180, 420, 200, 250, 390,
        140, 410, 330, 90, 460
    ],

    "Rating": [
        4.3, 4.5, 4.2, 4.1, 4.4,
        4.7, 4.5, 4.3, 4.0, 4.4,
        4.2, 4.5, 4.3, 4.6, 4.4
    ]
}

df = pd.DataFrame(data)

print("\n========== APPAREL & TEXTILES DATA ==========")
print(df)

# ---------------------------------------------------
# 2. Basic Data Analysis
# ---------------------------------------------------

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# ---------------------------------------------------
# 3. Feature Engineering
# ---------------------------------------------------

df["Revenue"] = df["Price"] * df["Quantity_Sold"]

print("\n========== REVENUE ==========")
print(df[["Product", "Revenue"]].sort_values(
    by="Revenue", ascending=False
))

# ---------------------------------------------------
# 4. Category Analysis
# ---------------------------------------------------

category_sales = df.groupby("Category")["Revenue"].sum()

print("\n========== CATEGORY REVENUE ==========")
print(category_sales.sort_values(ascending=False))

# ---------------------------------------------------
# 5. Material Analysis
# ---------------------------------------------------

material_sales = df.groupby("Material")["Revenue"].sum()

print("\n========== MATERIAL REVENUE ==========")
print(material_sales.sort_values(ascending=False))

# ---------------------------------------------------
# 6. Data Visualization
# ---------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(df["Product"], df["Revenue"])

plt.title("Revenue by Apparel Product")
plt.xlabel("Product")
plt.ylabel("Revenue")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 7. Machine Learning Preparation
# ---------------------------------------------------

ml_df = df.copy()

# Encode categorical variables
encoder_category = LabelEncoder()
encoder_material = LabelEncoder()

ml_df["Category"] = encoder_category.fit_transform(
    ml_df["Category"]
)

ml_df["Material"] = encoder_material.fit_transform(
    ml_df["Material"]
)

# ---------------------------------------------------
# 8. Select Features and Target
# ---------------------------------------------------

X = ml_df[
    [
        "Category",
        "Material",
        "Price",
        "Quantity_Sold",
        "Rating"
    ]
]

y = ml_df["Revenue"]

# ---------------------------------------------------
# 9. Train-Test Split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# 10. Random Forest Regression Model
# ---------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------------------------------
# 11. Prediction
# ---------------------------------------------------

y_pred = model.predict(X_test)

print("\n========== PREDICTIONS ==========")

results = pd.DataFrame({
    "Actual Revenue": y_test.values,
    "Predicted Revenue": y_pred
})

print(results)

# ---------------------------------------------------
# 12. Model Evaluation
# ---------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

# ---------------------------------------------------
# 13. Feature Importance
# ---------------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

# ---------------------------------------------------
# 14. Feature Importance Visualization
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

print("\n========== PROJECT COMPLETED ==========")
