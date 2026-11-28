import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.forecasting import forecast, train_model

st.set_page_config(page_title="Demand Forecasting", page_icon="📈", layout="wide")
st.title("📈 Retail Demand Forecasting & Inventory Recommendation")
st.caption("Gradient Boosting model with lag/rolling features · recursive multi-step forecast")

DATA = Path("data/demand_forecasting.csv")
MODEL = Path("models/demand_model.pkl")
METRICS = Path("models/metrics.json")

with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader("Upload sales CSV (optional)", type="csv",
                                help="Columns: Date, Store, Item, Category, Units_Sold, Price")
    horizon = st.slider("Forecast horizon (days)", 7, 56, 28, step=7)
    safety = st.slider("Safety factor", 1.0, 1.5, 1.2, step=0.05)

@st.cache_data(show_spinner=False)
def load_df(file):
    return pd.read_csv(file if file is not None else DATA)

@st.cache_resource(show_spinner="Training model…")
def get_model(_df, key):
    if key == "default" and MODEL.exists():
        try:
            bundle = joblib.load(MODEL)
            metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
            return bundle["model"], metrics, bundle["start_date"]
        except Exception:
            pass  # e.g. scikit-learn version mismatch -> retrain below
    return train_model(_df)

if uploaded is None and not DATA.exists():
    st.info("Upload a CSV in the sidebar, or add `data/demand_forecasting.csv` to the repo.")
    st.stop()

try:
    df = load_df(uploaded)
    model, metrics, start_date = get_model(df, "default" if uploaded is None else uploaded.name + str(uploaded.size))
    daily, summary = forecast(model, df, start_date, horizon, safety)
except Exception as e:
    st.error(f"Could not run forecast: {e}")
    st.stop()

if metrics:
    c = st.columns(4)
    c[0].metric("Validation MAE", f"{metrics['MAE']:.2f}")
    c[1].metric("Validation RMSE", f"{metrics['RMSE']:.2f}")
    c[2].metric("SMAPE", f"{metrics['SMAPE_pct']:.2f}%")
    c[3].metric("R²", f"{metrics['R2']:.4f}")

tab1, tab2, tab3 = st.tabs(["Overview", "Store / Item drill-down", "Inventory table"])

with tab1:
    st.subheader(f"Total forecast – next {horizon} days")
    st.line_chart(daily.groupby("Date")["Predicted_Units_Sold"].sum())
    a, b = st.columns(2)
    a.subheader("By store")
    a.bar_chart(daily.groupby("Store")["Predicted_Units_Sold"].sum())
    b.subheader("By category")
    b.bar_chart(daily.groupby("Category")["Predicted_Units_Sold"].sum())

with tab2:
    s = st.selectbox("Store", sorted(daily["Store"].unique()))
    i = st.selectbox("Item", sorted(daily[daily["Store"] == s]["Item"].unique()))
    hist = df[(df["Store"] == s) & (df["Item"] == i)].assign(Date=lambda x: pd.to_datetime(x["Date"]))
    fc = daily[(daily["Store"] == s) & (daily["Item"] == i)]
    chart = pd.concat([hist.set_index("Date")["Units_Sold"].tail(90).rename("Actual"),
                       fc.set_index("Date")["Predicted_Units_Sold"].rename("Forecast")], axis=1)
    st.line_chart(chart)

with tab3:
    st.dataframe(summary, use_container_width=True)
    st.download_button("⬇️ Download inventory plan (CSV)", summary.to_csv(index=False),
                       "inventory_forecast.csv", "text/csv")
    st.download_button("⬇️ Download daily forecast (CSV)", daily.to_csv(index=False),
                       "daily_forecast.csv", "text/csv")
