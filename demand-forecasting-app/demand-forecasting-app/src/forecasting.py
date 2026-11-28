"""Core demand-forecasting logic (cleaned up from Demand_forcasting.ipynb)."""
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
