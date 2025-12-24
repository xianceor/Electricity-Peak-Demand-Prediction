import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import joblib
import os
from collections import Counter

st.set_page_config(page_title="Electricity Peak Demand Dashboard", layout="wide")

DATA_PATH = r"c:\Users\lenovo\Downloads\Electricity Peak Prediction Model\hourly data(2000-2023).csv"
MODEL_PATH = r"c:\Users\lenovo\Downloads\Electricity Peak Prediction Model\model.joblib"


# ---------------------------------------------------------
# Load CSV
# ---------------------------------------------------------
@st.cache_data
def load_raw(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["timestamp"]) if os.path.exists(path) else None
    return df


# ---------------------------------------------------------
# Daily aggregation
# ---------------------------------------------------------
@st.cache_data
def aggregate_daily(df: pd.DataFrame):
    df = df.copy()

    if "timestamp" not in df.columns:
        raise ValueError("CSV missing 'timestamp' column")

    demand_col = next((c for c in ["electricity_demand", "demand", "load"] if c in df.columns), None)
    if demand_col is None:
        raise ValueError("CSV missing demand column")

    temp_col = next((c for c in ["temperature", "temp"] if c in df.columns), None)
    solar_col = next((c for c in ["solar_generation", "solar"] if c in df.columns), None)
    weekend_col = next((c for c in ["is_weekend", "weekend"] if c in df.columns), None)
    holiday_col = next((c for c in ["is_holiday", "holiday"] if c in df.columns), None)

    df["date"] = df["timestamp"].dt.date

    agg = {demand_col: "max"}
    if temp_col: agg[temp_col] = "mean"
    if solar_col: agg[solar_col] = "sum"
    if weekend_col: agg[weekend_col] = "max"
    if holiday_col: agg[holiday_col] = "max"

    daily = df.groupby("date").agg(agg).reset_index()
    daily.rename(columns={demand_col: "peak_demand"}, inplace=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["day_of_week"] = daily["date"].dt.weekday

    if temp_col:
        daily.rename(columns={temp_col: "temperature"}, inplace=True)
    else:
        daily["temperature"] = np.nan

    if solar_col:
        daily.rename(columns={solar_col: "solar_generation"}, inplace=True)
    else:
        daily["solar_generation"] = 0.0

    if weekend_col:
        daily.rename(columns={weekend_col: "is_weekend"}, inplace=True)
    else:
        daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)

    if holiday_col:
        daily.rename(columns={holiday_col: "is_holiday"}, inplace=True)
    else:
        daily["is_holiday"] = 0

    daily["target_peak_demand"] = daily["peak_demand"].shift(-1)
    daily = daily.dropna().reset_index(drop=True)
    return daily


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------
def build_features(daily: pd.DataFrame):
    X = daily[[
        "peak_demand", "temperature", "solar_generation",
        "is_weekend", "is_holiday", "day_of_week"
    ]].copy()

    y = daily["target_peak_demand"].values

    if X["temperature"].isna().any():
        X["temperature"] = X["temperature"].fillna(method="ffill").fillna(method="bfill").fillna(X["temperature"].median())

    return X.values, y, daily


# ---------------------------------------------------------
# Model training
# ---------------------------------------------------------
def train_model(X_train, y_train, model_type="RandomForest", n_estimators=100, random_state=42):
    if model_type == "RandomForest":
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    else:
        model = GradientBoostingRegressor(n_estimators=n_estimators, random_state=random_state)

    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------
# EXPERT SYSTEM LOGIC (Requirement-based)
# ---------------------------------------------------------
def expert_decision(predicted_demand, requirement, solar_gen, solar_cap, renewable_cap):

    # If demand does not exceed user-defined threshold → use grid only
    if predicted_demand <= requirement:
        return {
            "solar": 0.0,
            "renewable": 0.0,
            "grid": predicted_demand
        }

    # If exceeded → engage expert system
    demand_to_cover = predicted_demand

    solar_used = min(solar_gen, demand_to_cover, solar_cap)
    remaining = demand_to_cover - solar_used

    renewable_used = min(renewable_cap, remaining)
    remaining -= renewable_used

    grid_used = max(0, remaining)

    return {
        "solar": solar_used,
        "renewable": renewable_used,
        "grid": grid_used
    }


# ---------------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------------
st.title("📈 Electricity Peak Demand — Dashboard")

# Sidebar configuration
st.sidebar.header("Configuration")
show_preview = st.sidebar.checkbox("Show raw data", value=True)
model_choice = st.sidebar.selectbox("Model", ["RandomForest", "GradientBoosting"])
train_button = st.sidebar.button("Train / Retrain Model")
n_estimators = st.sidebar.slider("n_estimators", 10, 300, 100, 10)

# Requirement threshold (IMPORTANT FOR YOU)
st.sidebar.subheader("Your Requirement")
user_requirement = st.sidebar.number_input("Requirement threshold (kW)", value=900.0)

# Energy capacities
st.sidebar.subheader("Energy Capacity (kW)")
solar_capacity_kw = st.sidebar.number_input("Solar Capacity", value=600.0)
renewable_capacity_kw = st.sidebar.number_input("Renewable Capacity", value=700.0)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
raw = load_raw()
if raw is None:
    st.error("CSV file not found")
    st.stop()

if show_preview:
    st.subheader("Raw Data Sample")
    st.dataframe(raw.head())


# ---------------------------------------------------------
# Aggregate daily data
# ---------------------------------------------------------
with st.spinner("Aggregating daily data..."):
    try:
        daily = aggregate_daily(raw)
    except Exception as e:
        st.error(f"Aggregation error: {e}")
        st.stop()

st.subheader("Daily Peak Demand (sample)")
st.dataframe(daily.head())

X, y, daily_aligned = build_features(daily)


# ---------------------------------------------------------
# Date selection (STATIC CALENDAR RESTORED)
# ---------------------------------------------------------
st.sidebar.subheader("Select Prediction Base Date")
min_date = daily_aligned["date"].min().date()
max_date = daily_aligned["date"].max().date()

pred_base_date = st.sidebar.date_input(
    "Pick a date",
    value=max_date,
    min_value=min_date,
    max_value=max_date
)


# ---------------------------------------------------------
# Train/test split
# ---------------------------------------------------------
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]


# ---------------------------------------------------------
# Load or Train model
# ---------------------------------------------------------
model = None

if os.path.exists(MODEL_PATH) and not train_button:
    try:
        model = joblib.load(MODEL_PATH)
        st.sidebar.success("Loaded stored model")
    except:
        model = None

if model is None or train_button:
    with st.spinner("Training model..."):
        model = train_model(X_train, y_train, model_choice, n_estimators)
        joblib.dump(model, MODEL_PATH)
        st.sidebar.success("Model trained & saved")


# ---------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("R² Score", f"{r2:.3f}")


# ---------------------------------------------------------
# NEXT-DAY PREDICTION FOR SELECTED DATE
# ---------------------------------------------------------
st.subheader("Next-Day Prediction for Selected Date")

pred_row = daily_aligned[daily_aligned["date"].dt.date == pred_base_date]

if pred_row.empty:
    row = daily_aligned.iloc[-1]
else:
    row = pred_row.iloc[0]

feature_vec = np.array([[
    row["peak_demand"],
    row["temperature"],
    row["solar_generation"],
    row["is_weekend"],
    row["is_holiday"],
    row["day_of_week"],
]])

next_pred = float(model.predict(feature_vec)[0])
st.metric("Predicted Next-Day Peak", f"{next_pred:.2f} kW")


# ---------------------------------------------------------
# EXPERT SYSTEM OUTPUT
# ---------------------------------------------------------
decision = expert_decision(
    next_pred,
    user_requirement,
    float(row["solar_generation"]),
    solar_capacity_kw,
    renewable_capacity_kw
)

st.subheader("Energy Allocation (Expert System)")

a1, a2, a3 = st.columns(3)
a1.metric("Solar Used", f"{decision['solar']:.2f} kW")
a2.metric("Renewables Used", f"{decision['renewable']:.2f} kW")
a3.metric("Grid Used", f"{decision['grid']:.2f} kW")


# ---------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------
if hasattr(model, "feature_importances_"):
    fi = model.feature_importances_
    feat_names = ["peak_demand","temperature","solar_generation","is_weekend","is_holiday","day_of_week"]

    fi_df = pd.DataFrame({"feature": feat_names, "importance": fi}).sort_values("importance", ascending=False)

    st.subheader("Feature Importance")
    st.bar_chart(fi_df.set_index("feature"))
