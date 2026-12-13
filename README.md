# ⚡ Solar Inverter Fault Predictor

**Case Study no. 166** — *Module VIII: Dimensionality Reduction & Ensembles (CO5)*

An early-warning ML application that predicts whether a solar inverter is likely to experience a fault on the next day based on sensor readings (`temperature`, `voltage_ripple`, `load_percent`, and `unit_age`).

## Project Structure

```text
.
├── app.py                                      # Streamlit web app (entrypoint)
├── requirements.txt                            # Runtime dependencies for Streamlit Cloud
├── requirements-dev.txt                        # Development & notebook dependencies
├── .gitignore                                  # Ignored files (.venv, caches, OS files)
├── data/
│   └── inverter_data.csv                       # Synthetic 1,000 inverter-days dataset (seed=42)
├── models/
│   └── inverter_model.pkl                      # Trained GradientBoostingClassifier
└── notebooks/
    └── solar_inverter_fault_predictor.ipynb    # Data prep, training, deviance curve & analysis
```

## Local Setup & Run

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**.
3. Select this repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**.

## Model Summary & Retraining Policy

- **Model**: `GradientBoostingClassifier` (`n_estimators=100`, `learning_rate=0.05`, `max_depth=3`)
- **Validation ROC AUC**: `0.9946` | **Test ROC AUC**: `0.9887`
- **Retraining Cadence**: Retrain monthly (or quarterly) on rolling 6–12 months of verified logs, or immediately if rolling ROC AUC drops below `0.85` or after hardware/firmware changes.
