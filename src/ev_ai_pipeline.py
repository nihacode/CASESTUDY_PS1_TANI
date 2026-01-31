import os
import pandas as pd
import numpy as np

# -------------------------------
# 1. CHECK WORKING DIRECTORY
# -------------------------------
print("Working directory:", os.getcwd())

# -------------------------------
# 2. LOAD DATA (ABSOLUTE PATHS)
# -------------------------------
reg = pd.read_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\data\vehicle_registrations_detailed.csv"
)

infra = pd.read_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\data\ev_charging_infrastructure_india.csv"
)

policy = pd.read_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\data\ev_policy_incentives_india.csv"
)

print("All files loaded successfully")

# -------------------------------
# 3. CLEAN COLUMN NAMES
# -------------------------------
def clean_columns(df):
    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(" ", "_")
    )
    return df

reg = clean_columns(reg)
infra = clean_columns(infra)
policy = clean_columns(policy)

print("Registration columns:", reg.columns.tolist())

# -------------------------------
# 4. AUTO-DETECT REGISTRATION COUNT COLUMN
# -------------------------------
possible_count_cols = [
    "registration_count",
    "registrations",
    "vehicle_count",
    "total_vehicles",
    "count"
]

count_col = None
for col in possible_count_cols:
    if col in reg.columns:
        count_col = col
        break

if count_col is None:
    raise ValueError("❌ No registration count column found in registration dataset")

print(f"Using registration count column: {count_col}")

# -------------------------------
# 5. FILTER REQUIRED COLUMNS
# -------------------------------
reg = reg[[
    "state",
    "year",
    "fuel_type",
    "vehicle_category",
    count_col
]]

reg.dropna(inplace=True)
reg["fuel_type"] = reg["fuel_type"].str.upper()

# -------------------------------
# 6. AGGREGATE EV vs ICE
# -------------------------------
summary = (
    reg.groupby(["state", "year", "fuel_type"])[count_col]
    .sum()
    .reset_index()
)

pivot = summary.pivot_table(
    index=["state", "year"],
    columns="fuel_type",
    values=count_col,
    fill_value=0
).reset_index()

# Ensure EV & ICE columns exist
if "EV" not in pivot.columns:
    pivot["EV"] = 0
if "ICE" not in pivot.columns:
    pivot["ICE"] = 0

# -------------------------------
# 7. FEATURE ENGINEERING
# -------------------------------
pivot["ev_adoption_rate"] = pivot["EV"] / (pivot["EV"] + pivot["ICE"]).replace(0, np.nan)
pivot["ice_to_ev_ratio"] = pivot["EV"] / pivot["ICE"].replace(0, np.nan)

# -------------------------------
# 8. MERGE CHARGING INFRASTRUCTURE
# -------------------------------
infra = infra[["state", "year", "charging_stations"]]
infra["charging_stations"] = infra["charging_stations"].fillna(0)

pivot = pivot.merge(infra, on=["state", "year"], how="left")
pivot["charging_stations"].fillna(0, inplace=True)

pivot["stations_per_100k"] = pivot["charging_stations"] / 100000

# -------------------------------
# 9. MERGE POLICY DATA
# -------------------------------
policy["policy_active"] = 1
policy = policy[["state", "policy_active"]]

pivot = pivot.merge(policy, on="state", how="left")
pivot["policy_active"].fillna(0, inplace=True)

# -------------------------------
# 10. SAVE CLEANED DATA (TABLEAU INPUT)
# -------------------------------
pivot.to_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\output\cleaned_ev_dataset.csv",
    index=False
)
print("Cleaned dataset saved")

# ======================================================
# AI / MACHINE LEARNING SECTION
# ======================================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

features = [
    "ICE",
    "charging_stations",
    "stations_per_100k",
    "policy_active"
]

X = pivot[features].fillna(0)
y = pivot["ev_adoption_rate"].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 11. TRAIN MODEL
# -------------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# 12. EVALUATE MODEL
# -------------------------------
predictions = model.predict(X_test)

print("R2 Score:", round(r2_score(y_test, predictions), 3))
print("MAE:", round(mean_absolute_error(y_test, predictions), 4))

# -------------------------------
# 13. FORECAST NEXT 3 YEARS
# -------------------------------
future_forecasts = []

for i in range(1, 4):
    temp = pivot.copy()
    temp["year"] = temp["year"] + i
    temp["predicted_ev_adoption"] = model.predict(temp[features].fillna(0))
    future_forecasts.append(temp)

forecast_df = pd.concat(future_forecasts)

forecast_df.to_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\output\ev_forecast_output.csv",
    index=False
)
print("Forecast file saved")

# -------------------------------
# 14. FEATURE IMPORTANCE (EXPLAINABILITY)
# -------------------------------
importance_df = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

importance_df.to_csv(
    r"C:\Users\mailn\OneDrive\Documents\CASESTUDY_PS1_TANI\output\feature_importance.csv",
    index=False
)

print("Feature importance saved")
print("✅ AI-driven pipeline completed successfully")
