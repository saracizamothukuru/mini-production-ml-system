from pathlib import Path
import json
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from data_pipeline import fit_and_save_preprocessor, load_raw_data, split_data


def tune_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    best_thresh = 0.5
    best_score = -1.0
    for thresh in np.linspace(0.20, 0.80, 61):
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, preds, average="macro")
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
    return best_thresh, float(best_score)


def main():
    raw_df = load_raw_data("data/Telco-Customer-Churn.csv")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(raw_df)

    preprocessor = fit_and_save_preprocessor(X_train, "artifacts/preprocessor.joblib")
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    baseline_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    baseline_model.fit(X_train_t, y_train)
    base_val_probs = baseline_model.predict_proba(X_val_t)[:, 1]
    base_pr_auc = average_precision_score(y_val, base_val_probs)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    lgbm_model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1,
    )
    lgbm_model.fit(X_train_t, y_train)
    val_probs = lgbm_model.predict_proba(X_val_t)[:, 1]
    val_pr_auc = average_precision_score(y_val, val_probs)

    best_thresh, best_val_f1_macro = tune_threshold(y_val.to_numpy(), val_probs)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline_model, "artifacts/baseline_model.joblib")
    joblib.dump(lgbm_model, "artifacts/model.joblib")
    with open("artifacts/config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": best_thresh,
                "val_pr_auc_baseline": round(float(base_pr_auc), 4),
                "val_pr_auc_lgbm": round(float(val_pr_auc), 4),
                "val_f1_macro_tuned": round(best_val_f1_macro, 4),
            },
            f,
            indent=2,
        )

    print(f"Baseline Val PR-AUC: {base_pr_auc:.4f}")
    print(f"LightGBM Val PR-AUC: {val_pr_auc:.4f} | Tuned Threshold: {best_thresh:.2f} (Val F1-macro: {best_val_f1_macro:.4f})")


if __name__ == "__main__":
    main()