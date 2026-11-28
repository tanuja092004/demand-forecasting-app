"""Train once and save the model:  python train_model.py [path/to/csv]"""
import json
import sys
import joblib
import pandas as pd
from src.forecasting import train_model

csv = sys.argv[1] if len(sys.argv) > 1 else "data/demand_forecasting.csv"
df = pd.read_csv(csv)
model, metrics, start_date = train_model(df)
joblib.dump({"model": model, "start_date": start_date}, "models/demand_model.pkl", compress=3)
json.dump(metrics, open("models/metrics.json", "w"), indent=2)
print("Saved models/demand_model.pkl")
print(json.dumps(metrics, indent=2))
