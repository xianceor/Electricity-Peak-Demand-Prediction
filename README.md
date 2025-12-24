# Electricity Peak Demand Dashboard

This Streamlit app provides a lightweight dashboard for exploring daily peak electricity demand and training a fast model to predict next-day peak demand.

Files added:

- `Electricity.py` — Streamlit dashboard script (renamed from `streamlit_app.py`).
- `requirements.txt` — Python dependencies.

How it works

- Loads the raw hourly CSV `hourly data(2000-2023).csv` from the project folder.
- Aggregates to daily peak demand and builds simple features (peak, temperature, solar, weekend, holiday, day_of_week).
- Trains a fast tree-based model (RandomForest or GradientBoosting) and evaluates on a time-based test split.

Run locally (PowerShell):

```powershell
cd "c:\Users\lenovo\Downloads\Electricity Peak Prediction Model"
python -m pip install -r requirements.txt
streamlit run Electricity.py
```

Notes

- The notebook in this repo trains an LSTM; this dashboard uses a fast tree-based model so you can retrain interactively. To use a pretrained LSTM, export and load the model weights in `Electricity.py`.
- If your CSV uses different column names, the app will try some sensible fallbacks but may require small edits.

Code sections in `Electricity.py` (what does what)

- Imports & constants: load packages and set `DATA_PATH`/`MODEL_PATH`.
- Data loading: `load_raw()` reads the CSV with caching.
- Aggregation: `aggregate_daily()` converts hourly rows to daily peaks and constructs features.
- Feature builder: `build_features()` returns X, y and aligned daily DataFrame.
- Model training: `train_model()` trains a tree-based model (RandomForest or GradientBoosting).
- Streamlit UI: builds the sidebar and main panels, shows raw preview, trains/loads model, evaluates, plots, and permits CSV export.

If you want I can also:

- Add a CLI wrapper so you can run either the Streamlit app or a small CLI predictor.
- Wire in loading of your saved LSTM `model.joblib` or Keras HDF5 model for comparison.
