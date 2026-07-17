# House Price Predictor

A simple house price prediction app: a Jupyter notebook trains an XGBoost model, and a Streamlit app lets users enter property details to get an instant price estimate.

## Files

| File | Purpose |
|---|---|
| `house_price_predictor.ipynb` | Loads the data, trains the model, saves it |
| `house_price_model.pkl` | Trained XGBoost model |
| `feature_columns.pkl` | Exact feature order the model expects |
| `house_price_UI.py` | Streamlit app for predictions |
| `House_Price.csv` | Training data |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Files/folders excluded from version control |

## Current model in use

`XGBRegressor()` (XGBoost, default hyperparameters, no `random_state` set), trained on raw `Price` values.

Evaluated on an 80/20 test split (`random_state=42`):

| Metric | Value |
|---|---|
| R2 | 0.764 |
| MAE | $115,256 |
| RMSE | $182,367 |

Negative-prediction check:
- 0 negative predictions across all 14,620 real dataset rows.
- 0 negative predictions across 5,000 randomly generated extreme/out-of-range input combinations (min predicted price $59,899).

### A note on currency
The dataset's `Lattitude`/`Longitude` values (~52-53°N, -113 to -114°W) correspond to a US/Canadian region. The app displays prices in USD (`$`) to match the data's actual scale (dataset range: $78,000 - $7,700,000, mean ~$539,000).

## Setup

```bash
pip install -r requirements.txt
```

## Retrain the model

```bash
jupyter nbconvert --to notebook --execute --inplace house_price_predictor.ipynb
```

This regenerates `house_price_model.pkl`.

## Run locally

```bash
streamlit run house_price_UI.py
```

The app will open at `http://localhost:8501`.

## Deployment (Streamlit Community Cloud)

1. **Push the project to GitHub.**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   Make sure `house_price_model.pkl`, `feature_columns.pkl`, and `House_Price.csv` are committed — the app needs them at runtime. They're small (~2MB total combined), so no Git LFS is needed.

2. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.

3. **Click "New app"**, then select:
   - Repository: your repo
   - Branch: `main`
   - Main file path: `house_price_UI.py`

4. **Click "Deploy."** Streamlit Cloud installs everything from `requirements.txt` automatically and launches the app. First deploy typically takes 1-3 minutes.

5. **Any time you push new commits** (e.g. an updated model or UI changes) to the connected branch, the deployed app auto-updates within a minute or two — no manual redeploy needed.

### Things to double check before deploying
- `requirements.txt` is present and has all needed packages (`streamlit`, `xgboost`, `pandas`, `numpy`, `joblib`, `scikit-learn`).
- The `.pkl` files are committed to the repo (they are needed at runtime, not just locally).
- No secrets/API keys are hardcoded anywhere (none are used in this project, so this isn't a concern here).
- File paths in `house_price_UI.py` are relative (`"house_price_model.pkl"`, not an absolute local path) — already the case here, so no changes needed.
