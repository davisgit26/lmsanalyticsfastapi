"""
models/rf_model.py
==================
Random Forest model for student performance prediction.

Task 1 — Classification: predict risk level (low / medium / high)
Task 2 — Regression:     predict next semester CGPA

Run from project root:
    python -m models.rf_model
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, classification_report,
)

from config import SAVED_MODELS_DIR


# ─── Model filenames ──────────────────────────────────────────────────────────
CLF_PATH = os.path.join(SAVED_MODELS_DIR, "rf_classifier.pkl")
REG_PATH = os.path.join(SAVED_MODELS_DIR, "rf_regressor.pkl")


def build_rf_classifier() -> RandomForestClassifier:
    """
    Build the Random Forest classifier.

    Key settings:
        n_estimators=200    — 200 trees for stable predictions
        max_depth=12        — prevents overfitting on 500-student dataset
        class_weight=balanced — handles imbalanced risk classes
    """
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,          # use all CPU cores
    )


def build_rf_regressor() -> RandomForestRegressor:
    """
    Build the Random Forest regressor for CGPA prediction.
    """
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def train(data: dict) -> dict:
    """
    Train both RF classifier and regressor.

    Args:
        data: output from preprocessor.preprocess()

    Returns:
        Dictionary of evaluation metrics
    """
    print("\n[RF] Training Random Forest...")

    X_tr = data["X_train_static"]
    X_te = data["X_test_static"]
    yr_tr = data["y_train_reg"]
    yr_te = data["y_test_reg"]
    yc_tr = data["y_train_cls"]
    yc_te = data["y_test_cls"]

    # ── Train ─────────────────────────────────────────────────────────────────
    clf = build_rf_classifier()
    clf.fit(X_tr, yc_tr)

    reg = build_rf_regressor()
    reg.fit(X_tr, yr_tr)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    pred_cls  = clf.predict(X_te)
    pred_prob = clf.predict_proba(X_te)
    pred_reg  = reg.predict(X_te)

    accuracy = accuracy_score(yc_te, pred_cls)
    f1       = f1_score(yc_te, pred_cls, average="weighted")
    auc      = roc_auc_score(yc_te, pred_prob, multi_class="ovr", average="weighted")
    mae      = mean_absolute_error(yr_te, pred_reg)

    print(f"[RF] Accuracy:  {accuracy:.4f}")
    print(f"[RF] F1 Score:  {f1:.4f}")
    print(f"[RF] AUC-ROC:   {auc:.4f}")
    print(f"[RF] MAE:       {mae:.4f}")
    print()
    print("[RF] Classification Report:")
    print(classification_report(
        yc_te, pred_cls,
        target_names=["Low Risk", "Medium Risk", "High Risk"]
    ))

    # ── Feature importances ───────────────────────────────────────────────────
    from pipeline.preprocessor import STATIC_FEATURES
    import pandas as pd
    fi = pd.Series(clf.feature_importances_, index=STATIC_FEATURES)
    fi_sorted = fi.sort_values(ascending=False)
    print("[RF] Top 5 features:")
    for feat, imp in fi_sorted.head(5).items():
        print(f"     {feat:<25} {imp:.4f}")

    # ── Save models ───────────────────────────────────────────────────────────
    joblib.dump(clf, CLF_PATH)
    joblib.dump(reg, REG_PATH)
    print(f"\n[RF] Models saved to {SAVED_MODELS_DIR}/")

    return {
        "model":    "Random Forest",
        "accuracy": accuracy,
        "f1":       f1,
        "auc":      auc,
        "mae":      mae,
        "clf":      clf,
        "reg":      reg,
        "pred_cls":  pred_cls,
        "pred_prob": pred_prob,
        "pred_reg":  pred_reg,
        "y_test_cls": yc_te,
        "y_test_reg": yr_te,
        "feature_importances": fi_sorted.to_dict(),
    }


def load() -> tuple:
    """
    Load saved RF models from disk.

    Returns:
        (classifier, regressor)
    """
    if not os.path.exists(CLF_PATH) or not os.path.exists(REG_PATH):
        raise FileNotFoundError(
            "RF models not found. Run trainer.py first to train the models."
        )
    clf = joblib.load(CLF_PATH)
    reg = joblib.load(REG_PATH)
    return clf, reg


def predict(X_static: np.ndarray, clf, reg) -> dict:
    """
    Make a prediction for a single student.

    Args:
        X_static: scaled static feature vector (1 × n_features)
        clf:      trained RF classifier
        reg:      trained RF regressor

    Returns:
        {
            'risk_int':    0/1/2  (low/medium/high)
            'risk_label':  'low'/'medium'/'high'
            'confidence':  float 0-1
            'predicted_gpa': float
        }
    """
    from pipeline.preprocessor import risk_label

    risk_int   = int(clf.predict(X_static)[0])
    risk_probs = clf.predict_proba(X_static)[0]
    pred_gpa   = float(reg.predict(X_static)[0])
    confidence = float(risk_probs[risk_int])

    return {
        "risk_int":      risk_int,
        "risk_label":    risk_label(risk_int),
        "confidence":    round(confidence, 4),
        "predicted_gpa": round(max(0.0, min(4.0, pred_gpa)), 2),
    }


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.data_loader import load_all
    from pipeline.preprocessor import preprocess

    data     = load_all()
    prepared = preprocess(data["students"], data["cgpa"])
    results  = train(prepared)

    print(f"\n✓ RF training complete.")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  F1:       {results['f1']:.4f}")
    print(f"  AUC:      {results['auc']:.4f}")
    print(f"  MAE:      {results['mae']:.4f}")