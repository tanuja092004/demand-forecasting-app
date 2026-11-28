import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Units_Sold"
REQUIRED_COLS = ["Date", "Store", "Item", "Category", TARGET, "Price"]
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Store", "Item", "Price", "year", "month", "day", "day_of_week",
    "week_of_year", "day_of_year", "quarter", "is_weekend", "days_since_start",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_std_7",
]
CATEGORICAL_FEATURES = ["Category"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df[REQUIRED_COLS].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLS).drop_duplicates()
    df["Store"] = df["Store"].astype(int)
    df["Item"] = df["Item"].astype(int)
    df["Category"] = df["Category"].astype(str)
    df = df[df[TARGET] >= 0]
    return df.sort_values(["Store", "Item", "Date"]).reset_index(drop=True)


def remove_group_outliers(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["Store", "Item"])[TARGET]
    q1, q3 = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
    iqr = q3 - q1
    mask = (df[TARGET] >= q1 - 1.5 * iqr) & (df[TARGET] <= q3 + 1.5 * iqr)
    return df[mask].copy()


def create_features(df: pd.DataFrame, start_date=None) -> pd.DataFrame:
    df = df.sort_values(["Store", "Item", "Date"]).copy()
    start_date = start_date if start_date is not None else df["Date"].min()
    d = df["Date"]
    df["year"], df["month"], df["day"] = d.dt.year, d.dt.month, d.dt.day
    df["day_of_week"] = d.dt.dayofweek
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["day_of_year"] = d.dt.dayofyear
    df["quarter"] = d.dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["days_since_start"] = (d - start_date).dt.days

    g = df.groupby(["Store", "Item"])[TARGET]
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(1)
    sg = shifted.groupby([df["Store"], df["Item"]])
    for w in (7, 14, 28):
        df[f"rolling_mean_{w}"] = sg.transform(lambda s, w=w: s.rolling(w).mean())
    df["rolling_std_7"] = sg.transform(lambda s: s.rolling(7).std())
    return df


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL_FEATURES),
    ])
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3,
        min_samples_leaf=3, loss="huber", random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocessor", pre), ("model", model)])


def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    den = np.abs(y_true) + np.abs(y_pred)
    return 100 * np.mean(np.divide(np.abs(y_pred - y_true), den,
                                   out=np.zeros_like(den), where=den != 0))


def train_model(raw_df: pd.DataFrame, validation_days: int = 28):
    """Validate on the last `validation_days`, then retrain on everything.

    Returns (final_pipeline, metrics_dict, start_date).
    """
    df = remove_group_outliers(clean_data(raw_df))
    start_date = df["Date"].min()
    df_model = create_features(df, start_date).dropna(
        subset=NUMERIC_FEATURES + [TARGET])

    cutoff = df_model["Date"].max() - pd.Timedelta(days=validation_days - 1)
    train, valid = df_model[df_model["Date"] < cutoff], df_model[df_model["Date"] >= cutoff]
    q1, q3 = train[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    train = train[train[TARGET].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]

    pipe = build_pipeline().fit(train[FEATURE_COLS], train[TARGET])
    pred = pipe.predict(valid[FEATURE_COLS])
    y = valid[TARGET]
    metrics = {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "SMAPE_pct": float(smape(y, pred)),
        "R2": float(r2_score(y, pred)),
        "train_rows": int(len(train)), "valid_rows": int(len(valid)),
        "last_date": str(df["Date"].max().date()),
    }
    final = build_pipeline().fit(df_model[FEATURE_COLS], df_model[TARGET])
    return final, metrics, start_date


def forecast(model, raw_df: pd.DataFrame, start_date, horizon: int = 28,
             safety_factor: float = 1.20):
    """Recursive multi-step forecast. Returns (daily_forecast_df, summary_df)."""
    df = remove_group_outliers(clean_data(raw_df))
    last_date = df["Date"].max()
    info = (df.sort_values("Date").groupby(["Store", "Item"], as_index=False)
              .tail(1)[["Store", "Item", "Category", "Price"]])
    meta = {(int(r.Store), int(r.Item)): (r.Category, float(r.Price)) for r in info.itertuples()}
    hist = {(int(s), int(i)): g.sort_values("Date")[TARGET].astype(float).tolist()
            for (s, i), g in df.groupby(["Store", "Item"])}

    rows = []
    for fd in pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D"):
        feats, keys = [], []
        for key, h in hist.items():
            if len(h) < 28:
                continue
            cat, price = meta[key]
            feats.append({
                "Store": key[0], "Item": key[1], "Category": cat, "Price": price,
                "year": fd.year, "month": fd.month, "day": fd.day,
                "day_of_week": fd.dayofweek, "week_of_year": int(fd.isocalendar().week),
                "day_of_year": fd.dayofyear, "quarter": fd.quarter,
                "is_weekend": int(fd.dayofweek >= 5),
                "days_since_start": (fd - start_date).days,
                "lag_1": h[-1], "lag_7": h[-7], "lag_14": h[-14], "lag_28": h[-28],
                "rolling_mean_7": np.mean(h[-7:]), "rolling_mean_14": np.mean(h[-14:]),
                "rolling_mean_28": np.mean(h[-28:]), "rolling_std_7": np.std(h[-7:], ddof=1),
            })
            keys.append(key)
        if not feats:
            raise ValueError("Need at least 28 days of history per Store/Item.")
        preds = model.predict(pd.DataFrame(feats)[FEATURE_COLS])
        for key, f, p in zip(keys, feats, preds):
            p = max(0.0, float(p))
            rows.append({"Date": fd, "Store": key[0], "Item": key[1],
                         "Category": f["Category"], "Price": f["Price"],
                         "Predicted_Units_Sold": p})
            hist[key].append(p)

    daily = pd.DataFrame(rows)
    first7 = daily["Date"].min() + pd.Timedelta(days=6)
    f7 = (daily[daily["Date"] <= first7].groupby(["Store", "Item", "Category"])
          ["Predicted_Units_Sold"].sum().rename("Forecast Next 7 Days"))
    f28 = (daily.groupby(["Store", "Item", "Category"])["Predicted_Units_Sold"]
           .sum().rename(f"Forecast Next {horizon} Days"))
    summary = pd.concat([f7, f28], axis=1).reset_index()
    summary["Avg Daily Demand"] = summary[f"Forecast Next {horizon} Days"] / horizon
    summary["Recommended Stock"] = np.ceil(summary["Avg Daily Demand"] * safety_factor).astype(int)
    for c in ("Forecast Next 7 Days", f"Forecast Next {horizon} Days", "Avg Daily Demand"):
        summary[c] = summary[c].round().astype(int)
    summary = summary.sort_values(f"Forecast Next {horizon} Days", ascending=False).reset_index(drop=True)
    return daily, summary


# ======================= WEBSITE UI =======================
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

AUTHOR = "Tanuja Lokhande"
ROLE = "Data Science Intern, SCode Technology, Pune"
DATA = "demand_forecasting.csv"
BLUE, TEAL, ORANGE = "#2563eb", "#0d9488", "#f97316"

st.set_page_config(page_title="Demand Forecasting Platform", page_icon="📈", layout="wide")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #0d9488 100%);
       padding: 34px 38px; border-radius: 18px; color: #fff; margin-bottom: 22px;}
.hero h1 {margin: 0 0 6px 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .92; color: #fff;}
.badge {display:inline-block; background: rgba(255,255,255,.18); padding: 4px 12px;
        border-radius: 20px; font-size: .8rem; margin: 12px 8px 0 0; color:#fff;}
.kpi {background: #ffffff; border: 1px solid #e5e7eb; border-left: 5px solid #2563eb;
      border-radius: 12px; padding: 16px 18px; box-shadow: 0 1px 4px rgba(0,0,0,.06);}
.kpi .label {color: #6b7280; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {color: #111827; font-size: 1.7rem; font-weight: 700; line-height: 1.3;}
.kpi .sub {color: #6b7280; font-size: .8rem;}
.footer {text-align:center; color:#6b7280; font-size:.85rem; margin-top: 40px; padding: 18px 0;
         border-top: 1px solid #e5e7eb;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", color=BLUE):
    col.markdown(
        f'<div class="kpi" style="border-left-color:{color}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Controls")
    uploaded = st.file_uploader("Upload your own sales CSV", type="csv",
                                help="Columns: Date, Store, Item, Category, Units_Sold, Price")
    horizon = st.slider("Forecast horizon (days)", 7, 56, 28, step=7)
    safety = st.slider("Safety stock factor", 1.00, 1.50, 1.20, step=0.05,
                       help="Recommended stock = average daily demand x factor")
    st.divider()
    st.caption("Using the built-in demo dataset" if uploaded is None else f"Using: {uploaded.name}")


@st.cache_data(show_spinner=False)
def load_df(file):
    return pd.read_csv(file if file is not None else DATA)


@st.cache_resource(show_spinner="Training the model (about 20 seconds on first load)...")
def get_model(_df, key):
    return train_model(_df)


try:
    df = load_df(uploaded)
    key = "default" if uploaded is None else uploaded.name + str(uploaded.size)
    model, metrics, start_date = get_model(df, key)
    daily, summary = forecast(model, df, start_date, horizon, safety)
except Exception as e:
    st.error(f"Could not run the forecast: {e}")
    st.stop()

hist_all = df.assign(Date=pd.to_datetime(df["Date"]))
fc_col = f"Forecast Next {horizon} Days"

# ---------------- hero ----------------
st.markdown(f"""
<div class="hero">
  <h1>📈 Retail Demand Forecasting Platform</h1>
  <p>Predict store-level demand and get ready-to-use inventory recommendations.</p>
  <span class="badge">{daily['Store'].nunique()} stores</span>
  <span class="badge">{daily['Item'].nunique()} items</span>
  <span class="badge">{horizon}-day forecast</span>
  <span class="badge">R&sup2; {metrics['R2']:.3f}</span>
</div>
""", unsafe_allow_html=True)

# ---------------- KPI cards ----------------
total = int(daily["Predicted_Units_Sold"].sum())
top_store = daily.groupby("Store")["Predicted_Units_Sold"].sum().idxmax()
top_cat = daily.groupby("Category")["Predicted_Units_Sold"].sum().idxmax()
k = st.columns(4)
kpi(k[0], "Total forecast demand", f"{total:,}", f"units in next {horizon} days", BLUE)
kpi(k[1], "Avg daily demand", f"{total / horizon:,.0f}", "units per day, all stores", TEAL)
kpi(k[2], "Top store", f"Store {top_store}", "highest forecast demand", ORANGE)
kpi(k[3], "Top category", top_cat, "highest forecast demand", "#7c3aed")
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔍 Store & Item view", "📦 Inventory plan", "🧠 Model & method"])

# ---------------- tab 1: dashboard ----------------
with tab1:
    last_hist = hist_all.groupby("Date")["Units_Sold"].sum().tail(60)
    fut = daily.groupby("Date")["Predicted_Units_Sold"].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=last_hist.index, y=last_hist.values, name="Actual (last 60 days)",
                             line=dict(color=BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=fut.index, y=fut.values, name="Forecast",
                             line=dict(color=ORANGE, width=2.5, dash="dash")))
    fig.update_layout(title="Total demand: recent actuals vs forecast", template="plotly_white",
                      height=380, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
                      yaxis_title="Units sold", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    by_store = daily.groupby("Store")["Predicted_Units_Sold"].sum().reset_index()
    by_store["Store"] = "Store " + by_store["Store"].astype(str)
    f1 = px.bar(by_store, x="Store", y="Predicted_Units_Sold", color_discrete_sequence=[BLUE],
                title="Forecast by store", template="plotly_white")
    f1.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Units", xaxis_title="")
    a.plotly_chart(f1, use_container_width=True)

    by_cat = daily.groupby("Category")["Predicted_Units_Sold"].sum().reset_index()
    f2 = px.pie(by_cat, names="Category", values="Predicted_Units_Sold", hole=0.5,
                title="Forecast share by category", template="plotly_white")
    f2.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
    b.plotly_chart(f2, use_container_width=True)

    dow = daily.assign(Day=daily["Date"].dt.day_name()).groupby("Day")["Predicted_Units_Sold"].mean()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = dow.reindex(order).reset_index()
    f3 = px.bar(dow, x="Day", y="Predicted_Units_Sold", color_discrete_sequence=[TEAL],
                title="Average forecast by day of week (all items)", template="plotly_white")
    f3.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Avg units", xaxis_title="")
    st.plotly_chart(f3, use_container_width=True)

# ---------------- tab 2: drill-down ----------------
with tab2:
    c1, c2 = st.columns(2)
    s = c1.selectbox("Store", sorted(daily["Store"].unique()))
    i = c2.selectbox("Item", sorted(daily[daily["Store"] == s]["Item"].unique()))
    h = hist_all[(hist_all["Store"] == s) & (hist_all["Item"] == i)].sort_values("Date").tail(90)
    f = daily[(daily["Store"] == s) & (daily["Item"] == i)]
    cat = f["Category"].iloc[0]
    row = summary[(summary["Store"] == s) & (summary["Item"] == i)].iloc[0]

    m = st.columns(3)
    kpi(m[0], "Category", cat, f"Store {s} - Item {i}", BLUE)
    kpi(m[1], f"Forecast next {horizon} days", f"{int(row[fc_col]):,}", "units", TEAL)
    kpi(m[2], "Recommended stock", f"{int(row['Recommended Stock']):,}", "units per day to keep", ORANGE)

    g = go.Figure()
    g.add_trace(go.Scatter(x=h["Date"], y=h["Units_Sold"], name="Actual", line=dict(color=BLUE, width=2.5)))
    g.add_trace(go.Scatter(x=f["Date"], y=f["Predicted_Units_Sold"], name="Forecast",
                           line=dict(color=ORANGE, width=2.5, dash="dash")))
    g.update_layout(title=f"Store {s} - Item {i}: last 90 days and forecast", template="plotly_white",
                    height=400, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
                    yaxis_title="Units sold")
    st.plotly_chart(g, use_container_width=True)

# ---------------- tab 3: inventory ----------------
with tab3:
    f1c, f2c = st.columns(2)
    stores = f1c.multiselect("Filter by store", sorted(summary["Store"].unique()))
    cats = f2c.multiselect("Filter by category", sorted(summary["Category"].unique()))
    view = summary.copy()
    if stores:
        view = view[view["Store"].isin(stores)]
    if cats:
        view = view[view["Category"].isin(cats)]
    st.dataframe(view, use_container_width=True, height=430, hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download inventory plan (CSV)", view.to_csv(index=False),
                       "inventory_plan.csv", "text/csv", use_container_width=True)
    d2.download_button("⬇️ Download daily forecast (CSV)", daily.to_csv(index=False),
                       "daily_forecast.csv", "text/csv", use_container_width=True)

# ---------------- tab 4: model ----------------
with tab4:
    st.subheader("Validation performance (last 28 days, unseen data)")
    mm = st.columns(4)
    kpi(mm[0], "MAE", f"{metrics['MAE']:.2f}", "avg error in units", BLUE)
    kpi(mm[1], "RMSE", f"{metrics['RMSE']:.2f}", "penalises large errors", TEAL)
    kpi(mm[2], "SMAPE", f"{metrics['SMAPE_pct']:.2f}%", "symmetric % error", ORANGE)
    kpi(mm[3], "R&sup2;", f"{metrics['R2']:.4f}", "variance explained", "#7c3aed")
    st.write("")
    st.markdown("""
**How it works**
1. **Cleaning** - removes missing values, duplicates, negative sales and per-series outliers (IQR rule).
2. **Feature engineering** - calendar features (day of week, month, week of year, weekend), lag features (1, 7, 14, 28 days) and rolling mean/std.
3. **Model** - Gradient Boosting Regressor in a scikit-learn pipeline (scaling + one-hot encoding). It was compared with Linear Regression, Random Forest and a 7-day seasonal-naive baseline, and had the lowest RMSE.
4. **Time-based validation** - the last 28 days are held out so the model is tested on the future, not on shuffled data.
5. **Forecast** - predictions are made one day at a time, and each prediction feeds the next day's lag features.
6. **Inventory rule** - recommended stock = average daily demand x safety factor, rounded up.

**Limitations:** the demo data covers one year, so yearly seasonality is not learned, and accuracy drops for the later days of long horizons.
""")

st.markdown(f'<div class="footer">Built by <b>{AUTHOR}</b> · {ROLE}<br>'
            f'Python · scikit-learn · Streamlit · Plotly</div>', unsafe_allow_html=True)
