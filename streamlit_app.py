import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
from datetime import datetime

st.set_page_config(page_title="Electricity Peak Demand", layout="wide")

DEFAULT_CSV = r"c:\Users\lenovo\Downloads\Electricity Peak Prediction Model\hourly data(2000-2023).csv"
MODEL_PATH = r"c:\Users\lenovo\Downloads\Electricity Peak Prediction Model\model.joblib"


def css_header():
    st.markdown(
        """
        <style>
        .header {display:flex;align-items:center;gap:12px}
        .title {font-size:30px;font-weight:700}
        .sub {color:gray;font-size:12px}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_raw(path):
    if path is None or not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["timestamp"])


@st.cache_data
def aggregate_daily(df: pd.DataFrame):
    df = df.copy()
    if "timestamp" not in df.columns:
        raise ValueError("CSV missing 'timestamp' column")

    demand_col = next((c for c in ["electricity_demand", "demand", "load"] if c in df.columns), None)
    if demand_col is None:
        raise ValueError("CSV missing a demand column (expected 'electricity_demand')")

    temp_col = next((c for c in ["temperature", "temp"] if c in df.columns), None)
    solar_col = next((c for c in ["solar_generation", "solar"] if c in df.columns), None)
    weekend_col = next((c for c in ["is_weekend", "weekend"] if c in df.columns), None)
    holiday_col = next((c for c in ["is_holiday", "holiday"] if c in df.columns), None)

    df["date"] = df["timestamp"].dt.date

    agg = {demand_col: "max"}
    if temp_col:
        agg[temp_col] = "mean"
    if solar_col:
        agg[solar_col] = "sum"
    if weekend_col:
        agg[weekend_col] = "max"
    if holiday_col:
        agg[holiday_col] = "max"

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


def build_features(daily: pd.DataFrame):
    X = daily[["peak_demand", "temperature", "solar_generation", "is_weekend", "is_holiday", "day_of_week"]].copy()
    y = daily["target_peak_demand"].values
    if X["temperature"].isna().any():
        X["temperature"] = X["temperature"].fillna(method="ffill").fillna(method="bfill").fillna(X["temperature"].median())
    return X.values, y, daily


def train_model(X_train, y_train, model_choice="RandomForest", n_estimators=100):
    if model_choice == "RandomForest":
        model = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=42)
    else:
        model = GradientBoostingRegressor(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    return model


def compute_peak_mae(y_true, y_pred, percentile=95):
    threshold = np.percentile(y_true, percentile)
    idx = np.where(y_true.flatten() >= threshold)[0]
    if len(idx) == 0:
        return None
    return mean_absolute_error(y_true[idx], y_pred[idx])


def main():
    css_header()
    cols = st.columns([1, 5])
    with cols[0]:
        st.image("https://raw.githubusercontent.com/plotly/datasets/master/logo.png", width=64)
    with cols[1]:
        st.markdown("<div class='header'><div class='title'>Electricity Peak Demand</div><div class='sub'>Interactive dashboard — daily peak forecasting</div></div>", unsafe_allow_html=True)

    # Sidebar controls
    st.sidebar.header("Data & Model")
    uploaded = st.sidebar.file_uploader("Upload hourly CSV (optional)", type=["csv"]) 
    csv_path = None
    if uploaded is not None:
        df_raw = pd.read_csv(uploaded, parse_dates=["timestamp"]) if uploaded is not None else None
    else:
        df_raw = load_raw(DEFAULT_CSV)

    if df_raw is None:
        st.error("No CSV found or uploaded. Place the CSV in the project folder or upload one.")
        return

    with st.spinner("Aggregating daily data..."):
        try:
            daily = aggregate_daily(df_raw)
        except Exception as e:
            st.error(f"Failed to aggregate: {e}")
            return

    st.sidebar.markdown("---")
    st.sidebar.subheader("Model settings")
    model_choice = st.sidebar.selectbox("Model", ["RandomForest", "GradientBoosting"], index=0)
    n_estimators = st.sidebar.slider("n_estimators", 10, 500, 100, 10)
    retrain = st.sidebar.button("Train / Retrain")
    st.sidebar.markdown("---")
    st.sidebar.caption("Tip: upload a CSV to override the default file path.")

    # date filter
    min_date = daily["date"].min().date()
    max_date = daily["date"].max().date()
    dr = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(dr, tuple) and len(dr) == 2:
        start_date, end_date = dr
    else:
        start_date, end_date = min_date, max_date

    mask = (daily["date"].dt.date >= start_date) & (daily["date"].dt.date <= end_date)
    daily_view = daily.loc[mask].reset_index(drop=True)

    X, y, daily_aligned = build_features(daily_view)
    split = int(0.8 * len(X)) if len(X) > 10 else int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Load model if exists
    model = None
    if os.path.exists(MODEL_PATH) and not retrain:
        try:
            model = joblib.load(MODEL_PATH)
            st.sidebar.success("Loaded saved model")
        except Exception:
            model = None

    if model is None or retrain:
        with st.spinner("Training model..."):
            model = train_model(X_train, y_train, model_choice, n_estimators)
            try:
                joblib.dump(model, MODEL_PATH)
            except Exception:
                pass
            st.sidebar.success("Model trained")

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    peak_mae = compute_peak_mae(y_test, y_pred, 95)

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{mae:.2f}")
    m2.metric("R²", f"{r2:.3f}")
    if peak_mae is not None:
        m3.metric("Peak MAE (top5%)", f"{peak_mae:.2f}")
    else:
        m3.metric("Peak MAE (top5%)", "N/A")

    # Next day prediction
    last_row = daily_aligned.iloc[-1]
    feature_vec = np.array([[last_row["peak_demand"], last_row["temperature"], last_row["solar_generation"], last_row["is_weekend"], last_row["is_holiday"], last_row["day_of_week"]]])
    next_pred = model.predict(feature_vec)[0]
    m4.metric("Next day predicted peak", f"{next_pred:.2f}", delta=None)

    # Time series with range slider and peak shading
    fig = go.Figure()
    dates = daily_aligned["date"].dt.strftime('%Y-%m-%d')
    fig.add_trace(go.Scatter(x=dates.iloc[split:], y=y_test, mode='lines', name='Actual', line=dict(color='#1f77b4')))
    fig.add_trace(go.Scatter(x=dates.iloc[split:], y=y_pred, mode='lines', name='Predicted', line=dict(color='#ff7f0e')))
    # highlight top 5% days
    th = np.percentile(y_test, 95) if len(y_test) else None
    if th is not None:
        peak_mask = y_test >= th
        fig.add_trace(go.Scatter(x=dates.iloc[split:][peak_mask], y=y_test[peak_mask], mode='markers', name='Top 5% actual', marker=dict(color='red', size=8)))

    fig.update_layout(title='Actual vs Predicted (Test)', xaxis=dict(rangeslider=dict(visible=True)), height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Residuals and scatter
    residuals = y_test - y_pred
    c1, c2 = st.columns((2, 1))
    with c1:
        fig2 = px.scatter(x=y_test, y=y_pred, labels={'x': 'Actual', 'y': 'Predicted'}, title='Actual vs Predicted (Scatter)')
        fig2.add_shape(type='line', x0=min(y_test), y0=min(y_test), x1=max(y_test), y1=max(y_test), line=dict(dash='dash'))
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = px.histogram(residuals, nbins=30, title='Residuals distribution')
        st.plotly_chart(fig3, use_container_width=True)

    # Rolling MAE
    if len(y_test) >= 10:
        window = min(30, max(3, int(len(y_test)/10)))
        roll_mae = pd.Series(np.abs(residuals)).rolling(window=window).mean()
        st.subheader(f'Rolling MAE (window={window})')
        rfig = go.Figure()
        rfig.add_trace(go.Scatter(x=dates.iloc[split:], y=roll_mae, mode='lines', name='Rolling MAE'))
        st.plotly_chart(rfig, use_container_width=True)

    # Export predictions
    export_df = pd.DataFrame({
        'date': dates.iloc[split:].values,
        'actual': y_test,
        'predicted': y_pred
    })
    st.download_button('Download test predictions', data=export_df.to_csv(index=False).encode('utf-8'), file_name='predictions_test.csv')

    # Feature importance
    if hasattr(model, 'feature_importances_'):
        fi = model.feature_importances_
        feat_names = ["peak_demand", "temperature", "solar_generation", "is_weekend", "is_holiday", "day_of_week"]
        fi_df = pd.DataFrame({'feature': feat_names, 'importance': fi}).sort_values('importance', ascending=False)
        st.subheader('Feature importance')
        st.bar_chart(fi_df.set_index('feature'))

    st.markdown('---')
    st.caption('Built with Streamlit — improvements: better plots, peak-focused metrics, rolling errors, CSV upload')


if __name__ == '__main__':
    main()

