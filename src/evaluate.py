from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from data_pipeline import load_raw_data, split_data


def evaluate_predictions(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> dict:
    preds = (y_probs >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_probs)), 4),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro")), 4),
        "precision_churn": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall_churn": round(float(recall_score(y_true, preds, zero_division=0)), 4),
    }


def slice_metrics(X_df: pd.DataFrame, y_true: np.ndarray, y_probs: np.ndarray, threshold: float, col: str) -> dict:
    results = {}
    if col not in X_df.columns:
        return results
    for val, idx in X_df.groupby(col, dropna=False).groups.items():
        pos = X_df.index.get_indexer(idx)
        y_s = y_true[pos]
        p_s = y_probs[pos]
        pred_s = (p_s >= threshold).astype(int)
        results[str(val)] = {
            "count": int(len(y_s)),
            "churn_rate": round(float(np.mean(y_s)), 4),
            "f1_macro": round(float(f1_score(y_s, pred_s, average="macro", zero_division=0)), 4),
        }
    return results


def main():
    raw_df = load_raw_data("data/Telco-Customer-Churn.csv")
    _, _, X_test, _, _, y_test = split_data(raw_df)

    preprocessor = joblib.load("artifacts/preprocessor.joblib")
    baseline_model = joblib.load("artifacts/baseline_model.joblib")
    lgbm_model = joblib.load("artifacts/model.joblib")

    with open("artifacts/config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    threshold = float(config.get("threshold", 0.5))

    X_test_t = preprocessor.transform(X_test)
    y_test_arr = y_test.to_numpy()

    base_probs = baseline_model.predict_proba(X_test_t)[:, 1]
    lgbm_probs = lgbm_model.predict_proba(X_test_t)[:, 1]

    report = {
        "threshold_used": threshold,
        "test_baseline_at_0_5": evaluate_predictions(y_test_arr, base_probs, 0.5),
        "test_lgbm_at_0_5": evaluate_predictions(y_test_arr, lgbm_probs, 0.5),
        "test_lgbm_tuned": evaluate_predictions(y_test_arr, lgbm_probs, threshold),
        "slices_contract": slice_metrics(X_test, y_test_arr, lgbm_probs, threshold, "Contract"),
        "slices_internet": slice_metrics(X_test, y_test_arr, lgbm_probs, threshold, "InternetService"),
    }

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    with open("artifacts/metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved artifacts/metrics.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()