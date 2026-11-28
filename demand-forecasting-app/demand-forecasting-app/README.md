# 📈 Retail Demand Forecasting & Inventory Recommendation

Streamlit web app that forecasts store/item-level demand for the next 7–56 days and recommends stock levels.
Built from my internship project at SCode Technology.

**Model:** Gradient Boosting Regressor (best of Linear Regression, Random Forest, Gradient Boosting, Seasonal Naive baseline)
**Features:** calendar features, lags (1/7/14/28), rolling mean/std, price, store, item, category
**Validation (last 28 days):** MAE 1.71 · RMSE 2.17 · SMAPE 2.38% · R² 0.99

## Project structure
```
demand-forecasting-app/
├── app.py                  # Streamlit UI
├── train_model.py          # trains and saves models/demand_model.pkl
├── src/forecasting.py      # cleaning, features, model, recursive forecast
├── data/demand_forecasting.csv   # <-- put your dataset here
├── models/                 # saved model + metrics
├── requirements.txt
├── Dockerfile
└── .github/workflows/ci.yml
```

## Run locally
```bash
pip install -r requirements.txt
python train_model.py            # optional: saves the model
streamlit run app.py
```
Dataset columns: `Date, Store, Item, Category, Units_Sold, Price` (daily rows, at least 28 days per Store/Item).

## Deploy (free) on Streamlit Community Cloud
1. Push this repo to GitHub (including `data/demand_forecasting.csv` and `models/`).
2. Go to https://share.streamlit.io → **New app** → pick the repo, branch `main`, main file `app.py`.
3. Click **Deploy**. You get a public URL like `https://<name>.streamlit.app`.

## Docker
```bash
docker build -t demand-forecasting .
docker run -p 8501:8501 demand-forecasting
```
