"""
models/svm_model.py
===================
Support Vector Machine model for student performance prediction.

Task 1 — Classification: predict risk level (low / medium / high)
Task 2 — Regression:     predict next semester CGPA

Run from project root:
    python -m models.svm_model
"""

import numpy as np
import joblib
import os
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, classification_report,
)

from config import SAVED_MODELS_DIR


# ─── Model filenames ──────────────────────────────────────────────────────────
CLF_PATH = os.path.join(SAVED_MODELS_DIR, "svm_classifier.pkl")
REG_PATH = os.path.join(SAVED_MODELS_DIR, "svm_regressor.pkl")


def build_svm_classifier() -> SVC:
    """
    Build the SVM classifier.

    Key settings:
        kernel=rbf          — handles non-linear decision boundaries
        C=10                — regularisation (higher = less regularisation)
        class_weight=balanced — handles imbalanced risk classes
        probability=True    — needed for AUC-ROC calculation
    """
    return SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )


def build_svm_regressor() -> SVR:
    """
    Build the SVM regressor for CGPA prediction.
    """
    return SVR(
        kernel="rbf",
        C=10,
        gamma="scale",
        epsilon=0.1,
    )


def train(data: dict) -> dict:
    """
    Train both SVM classifier and regressor.

    Args:
        data: output from preprocessor.preprocess()

    Returns:
        Dictionary of evaluation metrics
    """
    print("\n[SVM] Training Support Vector Machine...")
    print("[SVM] Note: SVM can take 1-2 minutes on 2000+ samples...")

    X_tr  = data["X_train_static"]
    X_te  = data["X_test_static"]
    yr_tr = data["y_train_reg"]
    yr_te = data["y_test_reg"]
    yc_tr = data["y_train_cls"]
    yc_te = data["y_test_cls"]

    # ── Train ─────────────────────────────────────────────────────────────────
    clf = build_svm_classifier()
    clf.fit(X_tr, yc_tr)

    reg = build_svm_regressor()
    reg.fit(X_tr, yr_tr)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    pred_cls  = clf.predict(X_te)
    pred_prob = clf.predict_proba(X_te)
    pred_reg  = reg.predict(X_te)

    accuracy = accuracy_score(yc_te, pred_cls)
    f1       = f1_score(yc_te, pred_cls, average="weighted")
    auc      = roc_auc_score(yc_te, pred_prob, multi_class="ovr", average="weighted")
    mae      = mean_absolute_error(yr_te, pred_reg)

    print(f"[SVM] Accuracy:  {accuracy:.4f}")
    print(f"[SVM] F1 Score:  {f1:.4f}")
    print(f"[SVM] AUC-ROC:   {auc:.4f}")
    print(f"[SVM] MAE:       {mae:.4f}")
    print()
    print("[SVM] Classification Report:")
    print(classification_report(
        yc_te, pred_cls,
        target_names=["Low Risk", "Medium Risk", "High Risk"]
    ))

    # ── Save models ───────────────────────────────────────────────────────────
    joblib.dump(clf, CLF_PATH)
    joblib.dump(reg, REG_PATH)
    print(f"[SVM] Models saved to {SAVED_MODELS_DIR}/")

    return {
        "model":    "SVM",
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
    }


def load() -> tuple:
    """
    Load saved SVM models from disk.

    Returns:
        (classifier, regressor)
    """
    if not os.path.exists(CLF_PATH) or not os.path.exists(REG_PATH):
        raise FileNotFoundError(
            "SVM models not found. Run trainer.py first to train the models."
        )
    clf = joblib.load(CLF_PATH)
    reg = joblib.load(REG_PATH)
    return clf, reg


def predict(X_static: np.ndarray, clf, reg) -> dict:
    """
    Make a prediction for a single student.

    Args:
        X_static: scaled static feature vector (1 × n_features)
        clf:      trained SVM classifier
        reg:      trained SVM regressor

    Returns:
        {
            'risk_int':      0/1/2
            'risk_label':    'low'/'medium'/'high'
            'confidence':    float 0-1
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


if __name__ == "__main__":
    from pipeline.data_loader import load_all
    from pipeline.preprocessor import preprocess

    data     = load_all()
    prepared = preprocess(data["students"], data["cgpa"])
    results  = train(prepared)

    print(f"\n✓ SVM training complete.")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  F1:       {results['f1']:.4f}")
    print(f"  AUC:      {results['auc']:.4f}")
    print(f"  MAE:      {results['mae']:.4f}")