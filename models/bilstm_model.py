"""
models/bilstm_model.py
======================
Bidirectional LSTM model for student performance prediction.

Run from project root:
    python -m models.bilstm_model
"""

import numpy as np
import os
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, classification_report,
)
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout, Masking
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from config import SAVED_MODELS_DIR

MODEL_PATH    = os.path.join(SAVED_MODELS_DIR, "bilstm_model.keras")
GPA_MIDPOINTS = np.array([3.0, 2.0, 1.0])


def build_bilstm(seq_len: int, n_features: int, n_classes: int) -> Sequential:
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(seq_len, n_features)),
        # use_cudnn=False — required for left-padded sequences on Apple Metal
        Bidirectional(LSTM(64, return_sequences=True, dropout=0.2,
                           recurrent_dropout=0.1, use_cudnn=False)),
        Bidirectional(LSTM(32, dropout=0.2, use_cudnn=False)),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(data: dict) -> dict:
    print("\n[BiLSTM] Training Bidirectional LSTM model...")

    X_tr       = data["X_train_seq"]
    X_te       = data["X_test_seq"]
    ysr_te     = data["y_test_seq_reg"]
    ysc_te     = data["y_test_seq_cls"]
    ysc_tr_cat = data["y_train_seq_cat"]
    cwd        = data["class_weights"]
    seq_len    = data["seq_len"]
    n_features = data["n_seq_features"]
    n_classes  = data["n_classes"]

    model = build_bilstm(seq_len, n_features, n_classes)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        X_tr, ysc_tr_cat,
        validation_split=0.15,
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        class_weight=cwd,
        verbose=1,
    )

    epochs_trained = len(history.history["loss"])
    print(f"\n[BiLSTM] Trained for {epochs_trained} epochs")

    pred_prob = model.predict(X_te, verbose=0)
    pred_cls  = np.argmax(pred_prob, axis=1)
    pred_reg  = pred_prob.dot(GPA_MIDPOINTS)

    accuracy = accuracy_score(ysc_te, pred_cls)
    f1       = f1_score(ysc_te, pred_cls, average="weighted")
    auc      = roc_auc_score(ysc_te, pred_prob, multi_class="ovr", average="weighted")
    mae      = mean_absolute_error(ysr_te, pred_reg)

    print(f"[BiLSTM] Accuracy:  {accuracy:.4f}")
    print(f"[BiLSTM] F1 Score:  {f1:.4f}")
    print(f"[BiLSTM] AUC-ROC:   {auc:.4f}")
    print(f"[BiLSTM] MAE:       {mae:.4f}")
    print()
    print("[BiLSTM] Classification Report:")
    print(classification_report(ysc_te, pred_cls,
          target_names=["Low Risk", "Medium Risk", "High Risk"]))

    model.save(MODEL_PATH)
    print(f"[BiLSTM] Model saved to {MODEL_PATH}")

    return {
        "model": "BiLSTM", "accuracy": accuracy, "f1": f1,
        "auc": auc, "mae": mae, "keras_model": model,
        "history": history, "epochs_trained": epochs_trained,
        "pred_cls": pred_cls, "pred_prob": pred_prob,
        "pred_reg": pred_reg, "y_test_cls": ysc_te, "y_test_reg": ysr_te,
    }


def load() -> Sequential:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("BiLSTM model not found. Run trainer.py first.")
    return load_model(MODEL_PATH)


def predict(X_seq: np.ndarray, model) -> dict:
    from pipeline.preprocessor import risk_label
    pred_prob  = model.predict(X_seq, verbose=0)[0]
    risk_int   = int(np.argmax(pred_prob))
    return {
        "risk_int":      risk_int,
        "risk_label":    risk_label(risk_int),
        "confidence":    round(float(pred_prob[risk_int]), 4),
        "predicted_gpa": round(max(0.0, min(4.0, float(pred_prob.dot(GPA_MIDPOINTS)))), 2),
    }


if __name__ == "__main__":
    from pipeline.data_loader import load_all
    from pipeline.preprocessor import preprocess
    data     = load_all()
    prepared = preprocess(data["students"], data["cgpa"])
    results  = train(prepared)
    print(f"\n✓ BiLSTM  Acc:{results['accuracy']:.4f}  F1:{results['f1']:.4f}  AUC:{results['auc']:.4f}  MAE:{results['mae']:.4f}")