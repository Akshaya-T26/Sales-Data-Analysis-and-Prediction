
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==========================================================
# 1. FILE PATHS
# ==========================================================

# Project folder is the parent of the python folder.
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_FOLDER / "data" / "Sample_Sales_Data.xlsx"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

OUTPUT_FOLDER.mkdir(exist_ok=True)

print("WEEK 4 - SALES DATA ANALYSIS")
print("=" * 50)

# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_excel(DATA_FILE)

# Remove extra spaces from column names
df.columns = df.columns.astype(str).str.strip()

print("\nOriginal Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

# ==========================================================
# 3. DATA CLEANING
# ==========================================================

# Convert date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Convert numeric columns
numeric_columns = [
    "Units Sold",
    "Manufacturing Price",
    "Sale Price",
    "Gross Sales",
    "Discounts",
    "Sales",
    "COGS",
    "Profit",
    "Month Number",
    "Year"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove duplicate rows
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

# Remove rows where target Sales is missing
df = df.dropna(subset=["Sales"])

# Handle missing categorical values
categorical_columns = [
    "Segment",
    "Country",
    "Product",
    "Discount Band",
    "Month Name"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown").astype(str).str.strip()

# Fill missing numerical values with median
for col in numeric_columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# Remove invalid dates
df = df.dropna(subset=["Date"])

# Remove records with negative units sold
df = df[df["Units Sold"] >= 0].copy()

# Create date-related features
df["Year"] = df["Date"].dt.year
df["Month Number"] = df["Date"].dt.month
df["Month Name"] = df["Date"].dt.month_name()

# Create sales per unit
df["Sales_Per_Unit"] = (
    df["Sales"] / df["Units Sold"].replace(0, pd.NA)
).fillna(0)

# Save cleaned dataset
df.to_csv(
    OUTPUT_FOLDER / "cleaned_sales_data.csv",
    index=False
)

print("\nDATA CLEANING COMPLETED")
print("Duplicate rows removed:", duplicates)
print("Cleaned Dataset Shape:", df.shape)

# ==========================================================
# 4. EXPLORATORY DATA ANALYSIS
# ==========================================================

print("\nEXPLORATORY DATA ANALYSIS")
print("=" * 50)

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Sales by segment
sales_by_segment = (
    df.groupby("Segment")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales by Segment:")
print(sales_by_segment)

# Sales by country
sales_by_country = (
    df.groupby("Country")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales by Country:")
print(sales_by_country)

# Sales by product
sales_by_product = (
    df.groupby("Product")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales by Product:")
print(sales_by_product)

# Profit by segment
profit_by_segment = (
    df.groupby("Segment")["Profit"]
    .sum()
    .sort_values(ascending=False)
)

print("\nProfit by Segment:")
print(profit_by_segment)

# Yearly sales
yearly_sales = df.groupby("Year")["Sales"].sum()

print("\nYearly Sales:")
print(yearly_sales)

# Save EDA tables
sales_by_segment.to_csv(
    OUTPUT_FOLDER / "sales_by_segment.csv"
)

sales_by_country.to_csv(
    OUTPUT_FOLDER / "sales_by_country.csv"
)

sales_by_product.to_csv(
    OUTPUT_FOLDER / "sales_by_product.csv"
)

profit_by_segment.to_csv(
    OUTPUT_FOLDER / "profit_by_segment.csv"
)

yearly_sales.to_csv(
    OUTPUT_FOLDER / "yearly_sales.csv"
)

# ==========================================================
# 5. DATA VISUALIZATION
# ==========================================================

sns.set_theme(style="whitegrid")

# Chart 1: Sales by Segment
plt.figure(figsize=(9, 5))
sns.barplot(
    x=sales_by_segment.index,
    y=sales_by_segment.values
)
plt.title("Sales by Segment")
plt.xlabel("Segment")
plt.ylabel("Total Sales")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "sales_by_segment.png")
plt.show()

# Chart 2: Sales by Country
plt.figure(figsize=(9, 5))
sns.barplot(
    x=sales_by_country.index,
    y=sales_by_country.values
)
plt.title("Sales by Country")
plt.xlabel("Country")
plt.ylabel("Total Sales")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "sales_by_country.png")
plt.show()

# Chart 3: Sales by Product
plt.figure(figsize=(9, 5))
sns.barplot(
    x=sales_by_product.index,
    y=sales_by_product.values
)
plt.title("Sales by Product")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "sales_by_product.png")
plt.show()

# Chart 4: Monthly Sales Trend
monthly_sales = (
    df.groupby(["Year", "Month Number"])["Sales"]
    .sum()
    .reset_index()
    .sort_values(["Year", "Month Number"])
)

monthly_sales["Period"] = (
    monthly_sales["Year"].astype(str)
    + "-"
    + monthly_sales["Month Number"].astype(str).str.zfill(2)
)

plt.figure(figsize=(12, 5))
sns.lineplot(
    data=monthly_sales,
    x="Period",
    y="Sales",
    marker="o"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "monthly_sales_trend.png")
plt.show()

# Chart 5: Profit by Segment
plt.figure(figsize=(9, 5))
sns.barplot(
    x=profit_by_segment.index,
    y=profit_by_segment.values
)
plt.title("Profit by Segment")
plt.xlabel("Segment")
plt.ylabel("Total Profit")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "profit_by_segment.png")
plt.show()

# ==========================================================
# 6. REGRESSION MODEL - PREDICT SALES
# ==========================================================

print("\nSALES PREDICTION USING REGRESSION")
print("=" * 50)

# Select input features
# Exclude Gross Sales, Discounts, COGS and Profit
# because these are directly related to Sales.
features = [
    "Units Sold",
    "Sale Price",
    "Manufacturing Price",
    "Segment",
    "Country",
    "Product",
    "Discount Band",
    "Year",
    "Month Number"
]

X = df[features]
y = df["Sales"]

categorical_features = [
    "Segment",
    "Country",
    "Product",
    "Discount Band"
]

numerical_features = [
    "Units Sold",
    "Sale Price",
    "Manufacturing Price",
    "Year",
    "Month Number"
]

# Preprocessing numerical data
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Preprocessing categorical data
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Create Random Forest regression model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    ))
])

# Sort records chronologically
df_sorted = df.sort_values("Date")

X = df_sorted[features]
y = df_sorted["Sales"]

# Split data: first 80% training, last 20% testing
split_index = int(len(df_sorted) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train model
model.fit(X_train, y_train)

# Predict sales
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save predictions
prediction_results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": predictions
})

prediction_results.to_csv(
    OUTPUT_FOLDER / "sales_predictions.csv",
    index=False
)

# Chart 6: Actual vs Predicted Sales
plt.figure(figsize=(7, 6))

sns.scatterplot(
    x=prediction_results["Actual Sales"],
    y=prediction_results["Predicted Sales"]
)

minimum = min(
    prediction_results["Actual Sales"].min(),
    prediction_results["Predicted Sales"].min()
)

maximum = max(
    prediction_results["Actual Sales"].max(),
    prediction_results["Predicted Sales"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "actual_vs_predicted_sales.png"
)

plt.show()

# ==========================================================
# 7. FEATURE IMPORTANCE
# ==========================================================

preprocessor_fitted = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor_fitted.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": regressor.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_FOLDER / "model_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Important Features for Sales Prediction")
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "model_feature_importance.png"
)

plt.show()

# ==========================================================
# 8. BUSINESS INSIGHTS AND RECOMMENDATIONS
# ==========================================================

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_units = df["Units Sold"].sum()

average_sales = df["Sales"].mean()

profit_margin = (
    total_profit / total_sales * 100
    if total_sales != 0 else 0
)

best_segment = sales_by_segment.idxmax()
best_country = sales_by_country.idxmax()
best_product = sales_by_product.idxmax()
best_profit_segment = profit_by_segment.idxmax()

summary = f"""
WEEK 4 - SALES DATA ANALYSIS REPORT

1. DATASET OVERVIEW

Total Records: {len(df)}
Total Columns: {len(df.columns)}
Start Date: {df['Date'].min().date()}
End Date: {df['Date'].max().date()}

2. BUSINESS METRICS

Total Sales: {total_sales:,.2f}
Total Profit: {total_profit:,.2f}
Total Units Sold: {total_units:,.0f}
Average Sales: {average_sales:,.2f}
Profit Margin: {profit_margin:.2f}%

3. KEY FINDINGS

Highest Sales Segment: {best_segment}
Highest Sales Country: {best_country}
Highest Sales Product: {best_product}
Highest Profit Segment: {best_profit_segment}

4. REGRESSION MODEL

Algorithm: Random Forest Regressor
MAE: {mae:,.2f}
RMSE: {rmse:,.2f}
R2 Score: {r2:.4f}

MAE represents the average absolute prediction error.
RMSE gives greater weight to larger prediction errors.
R2 measures how much variation in test-set Sales is explained
by the model. A low or negative score indicates weak predictive
performance.

5. BUSINESS RECOMMENDATIONS

1. Focus on products and segments generating high sales.
2. Compare profit and sales before planning promotions.
3. Monitor monthly sales to identify seasonal patterns.
4. Review country-wise performance to identify opportunities.
5. Use model predictions as estimates, not guaranteed sales.

"""

# Save report
with open(
    OUTPUT_FOLDER / "analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\n")
print(summary)

print("\n" + "=" * 50)
print("WEEK 4 ANALYSIS COMPLETED SUCCESSFULLY!")
print("Check your outputs folder for results.")
print("=" * 50)
