\# Telco Customer Churn Prediction System



End-to-end machine learning pipeline for predicting customer churn on the Telco Customer Churn dataset using Scikit-Learn, LightGBM, FastAPI, Pydantic, and Pytest.



\## Project Structure



\- `data/Telco-Customer-Churn.csv` — Raw customer churn dataset

\- `src/data\_pipeline.py` — Data loading, type coercion, stratified 60/20/20 train/validation/test split, and preprocessing pipeline

\- `src/train.py` — Trains Logistic Regression baseline and LightGBM classifier, tunes decision threshold on validation F1-macro, and saves artifacts

\- `src/evaluate.py` — Evaluates saved models on the test set and computes slice metrics (`Contract`, `InternetService`) into `artifacts/metrics.json`

\- `serving/app.py` — FastAPI service exposing `/health` and `/predict` endpoints with Pydantic input validation

\- `tests/test\_pipeline\_and\_api.py` — Automated unit and API tests via Pytest

\- `artifacts/` — Saved preprocessor, models, threshold config, and evaluation metrics



\## Test Set Summary



\- \*\*Tuned Probability Threshold:\*\* `0.58`

\- \*\*Baseline (Logistic Regression @ 0.50):\*\* PR-AUC `0.6235`, Macro F1 `0.7139`, Churn Precision `0.5084`, Churn Recall `0.8102`

\- \*\*LightGBM (@ 0.50):\*\* PR-AUC `0.5983`, Macro F1 `0.7098`, Churn Precision `0.5228`, Churn Recall `0.7059`

\- \*\*LightGBM (Tuned @ 0.58):\*\* PR-AUC `0.5983`, Macro F1 `0.7118`, Churn Precision `0.5501`, Churn Recall `0.6310`



\## Run Commands (Windows `cmd`)



Activate the virtual environment from `D:\\mini-production-ml-system`:



```cmd

.venv\\Scripts\\activate

python src\\data\_pipeline.py

python src\\train.py

python src\\evaluate.py

pytest -v

