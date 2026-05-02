"""
pipeline/preprocessor.py
========================
Feature engineering for the student performance prediction models.

Takes raw data from data_loader and produces:
    1. Static feature matrix  — for Random Forest and SVM
    2. Sequence feature matrix — for LSTM and BiLSTM

Run from project root:
    python -m pipeline.preprocessor
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical

from config import MAX_SEQ_LEN, MIN_SEMESTERS, RISK_THRESHOLDS


# ─── Feature lists ────────────────────────────────────────────────────────────

# Features used by Random Forest and SVM (static per prediction point)
STATIC_FEATURES = [
    "cumulative_gpa",       # Current CGPA — strongest predictor
    "semester_gpa",         # This semester's GPA
    "sem_index",            # Which semester (1, 2, 3 ... 8)
    "level",                # Academic level 100-400
    "aggregate_score",      # WASSCE entry grade
    "credits_attempted",
    "credits_earned",
    "courses_passed",
    "courses_failed",
    "gender_enc",
    "residential_enc",
    "sponsorship_enc",
    "entry_enc",
    "cgpa_lag1",            # Previous semester CGPA
    "cgpa_lag2",            # Two semesters ago CGPA
    "cgpa_trend",           # Change from last semester
    "sem_gpa_trend",        # Change in semester GPA
]

# Features used by LSTM and BiLSTM (per timestep in sequence)
SEQUENCE_FEATURES = [
    "semester_gpa",
    "cumulative_gpa",
    "credits_attempted",
    "courses_passed",
    "courses_failed",
    "sem_index",
]


# ─── Risk classification ──────────────────────────────────────────────────────

def classify_risk(cgpa: float) -> int:
    """
    Convert a CGPA value to a risk class integer.
        2 = high   (CGPA < 1.5)
        1 = medium (CGPA < 2.5)
        0 = low    (CGPA >= 2.5)
    """
    if cgpa < RISK_THRESHOLDS["high"]:
        return 2
    if cgpa < RISK_THRESHOLDS["medium"]:
        return 1
    return 0


def risk_label(risk_int: int) -> str:
    return {0: "low", 1: "medium", 2: "high"}[risk_int]


def risk_to_traffic_light(risk_int: int) -> str:
    return {0: "green", 1: "amber", 2: "red"}[risk_int]


def student_message(risk_int: int) -> str:
    messages = {
        0: "You are on track for a strong semester. Keep up the good work and maintain your study habits.",
        1: "Your performance shows some areas that need attention. Consider visiting your lecturer during office hours.",
        2: "You may need additional academic support next semester. Please speak with your academic advisor as soon as possible.",
    }
    return messages[risk_int]


# ─── Main preprocessing function ─────────────────────────────────────────────

def preprocess(students: pd.DataFrame, cgpa: pd.DataFrame) -> dict:
    """
    Full preprocessing pipeline.

    Args:
        students: DataFrame from load_students()
        cgpa:     DataFrame from load_cgpa_records()

    Returns:
        Dictionary with everything needed for training:
        {
            # Static (RF + SVM)
            'X_train_static', 'X_test_static',
            'y_train_reg',    'y_test_reg',
            'y_train_cls',    'y_test_cls',
            'static_scaler',

            # Sequence (LSTM + BiLSTM)
            'X_train_seq', 'X_test_seq',
            'y_train_seq_reg', 'y_test_seq_reg',
            'y_train_seq_cls', 'y_test_seq_cls',
            'y_train_seq_cat', 'y_test_seq_cat',
            'seq_scaler',

            # Utilities
            'class_weights',
            'n_classes',
            'seq_len',
            'n_seq_features',
            'encoders',
            'merged_df',     # full engineered dataframe (for prediction)
        }
    """

    print("[Preprocessor] Starting feature engineering...")

    # ── Step 1: Sort CGPA records chronologically ─────────────────────────────
    cgpa = cgpa.sort_values(
        ["student_id", "academic_year", "semester"]
    ).reset_index(drop=True)

    # Semester index — 1 = first semester ever, 8 = last
    cgpa["sem_index"] = cgpa.groupby("student_id").cumcount() + 1

    # ── Step 2: Merge student demographics into CGPA records ──────────────────
    df = cgpa.merge(
        students[[
            "student_id", "aggregate_score", "gender",
            "residential_status", "sponsorship_type", "entry_qualification"
        ]],
        on="student_id",
        how="left"
    )

    # ── Step 3: Encode categorical features ───────────────────────────────────
    encoders = {}
    for col, enc_col in [
        ("gender",             "gender_enc"),
        ("residential_status", "residential_enc"),
        ("sponsorship_type",   "sponsorship_enc"),
        ("entry_qualification","entry_enc"),
    ]:
        le = LabelEncoder()
        df[enc_col] = le.fit_transform(df[col].fillna("unknown"))
        encoders[col] = le

    # ── Step 4: Create target — next semester's cumulative GPA ────────────────
    df["next_cgpa"] = df.groupby("student_id")["cumulative_gpa"].shift(-1)

    # Drop last semester per student — no target available
    df = df.dropna(subset=["next_cgpa"]).reset_index(drop=True)

    # Risk classification target
    df["risk_label"] = df["next_cgpa"].apply(classify_risk)

    # ── Step 5: Lag and trend features ───────────────────────────────────────
    df["cgpa_lag1"] = (
        df.groupby("student_id")["cumulative_gpa"]
        .shift(1)
        .fillna(df["cumulative_gpa"])
    )
    df["cgpa_lag2"] = (
        df.groupby("student_id")["cumulative_gpa"]
        .shift(2)
        .fillna(df["cumulative_gpa"])
    )
    df["cgpa_trend"] = df["cumulative_gpa"] - df["cgpa_lag1"]
    df["sem_gpa_trend"] = (
        df.groupby("student_id")["semester_gpa"]
        .diff()
        .fillna(0)
    )

    print(f"[Preprocessor] Engineered dataset: {len(df)} rows")
    print(f"[Preprocessor] Risk distribution: {dict(df['risk_label'].value_counts().sort_index())}")

    # ── Step 6: Static feature matrix (RF + SVM) ─────────────────────────────
    X_static = df[STATIC_FEATURES].fillna(0).values
    y_reg    = df["next_cgpa"].values
    y_cls    = df["risk_label"].values

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X_static, y_reg, y_cls,
        test_size=0.2,
        random_state=42,
        stratify=y_cls
    )

    static_scaler = StandardScaler()
    X_tr_s = static_scaler.fit_transform(X_tr)
    X_te_s = static_scaler.transform(X_te)

    print(f"[Preprocessor] Static — Train: {len(X_tr_s)} | Test: {len(X_te_s)}")

    # ── Step 7: Sequence feature matrix (LSTM + BiLSTM) ──────────────────────
    X_seq, y_seq_reg, y_seq_cls = _build_sequences(df)

    # Scale sequences
    seq_scaler = MinMaxScaler()
    flat        = X_seq.reshape(-1, X_seq.shape[-1])
    flat_scaled = seq_scaler.fit_transform(flat)
    X_seq_s     = flat_scaled.reshape(X_seq.shape)

    Xs_tr, Xs_te, ysr_tr, ysr_te, ysc_tr, ysc_te = train_test_split(
        X_seq_s, y_seq_reg, y_seq_cls,
        test_size=0.2,
        random_state=42,
        stratify=y_seq_cls
    )

    n_classes   = 3
    ysc_tr_cat  = to_categorical(ysc_tr, n_classes)
    ysc_te_cat  = to_categorical(ysc_te, n_classes)

    print(f"[Preprocessor] Sequences — Train: {len(Xs_tr)} | Test: {len(Xs_te)}")

    # ── Step 8: Class weights for imbalanced data ─────────────────────────────
    cw  = compute_class_weight("balanced", classes=np.unique(yc_tr), y=yc_tr)
    cwd = dict(enumerate(cw))

    print("[Preprocessor] Done.")

    return {
        # Static (RF + SVM)
        "X_train_static":  X_tr_s,
        "X_test_static":   X_te_s,
        "y_train_reg":     yr_tr,
        "y_test_reg":      yr_te,
        "y_train_cls":     yc_tr,
        "y_test_cls":      yc_te,
        "static_scaler":   static_scaler,

        # Sequence (LSTM + BiLSTM)
        "X_train_seq":     Xs_tr,
        "X_test_seq":      Xs_te,
        "y_train_seq_reg": ysr_tr,
        "y_test_seq_reg":  ysr_te,
        "y_train_seq_cls": ysc_tr,
        "y_test_seq_cls":  ysc_te,
        "y_train_seq_cat": ysc_tr_cat,
        "y_test_seq_cat":  ysc_te_cat,
        "seq_scaler":      seq_scaler,

        # Utilities
        "class_weights":   cwd,
        "n_classes":       n_classes,
        "seq_len":         MAX_SEQ_LEN,
        "n_seq_features":  len(SEQUENCE_FEATURES),
        "encoders":        encoders,
        "merged_df":       df,
    }


def _build_sequences(df: pd.DataFrame) -> tuple:
    """
    Build padded sequences from per-student CGPA records for LSTM/BiLSTM.

    For each student at each point in time, we take their last MAX_SEQ_LEN
    semesters of data as the input sequence and their next_cgpa as the target.

    Sequences shorter than MAX_SEQ_LEN are zero-padded on the left.
    """
    X_seq, y_reg, y_cls = [], [], []

    for sid, grp in df.groupby("student_id"):
        grp = grp.sort_values("sem_index").reset_index(drop=True)

        if len(grp) < MIN_SEMESTERS:
            continue

        seq_vals = grp[SEQUENCE_FEATURES].values

        for i in range(1, len(grp) + 1):
            # Sequence = all history up to point i
            seq = seq_vals[max(0, i - MAX_SEQ_LEN):i]

            # Zero-pad on the left to MAX_SEQ_LEN
            padded = np.zeros((MAX_SEQ_LEN, len(SEQUENCE_FEATURES)), dtype=np.float32)
            padded[-len(seq):] = seq

            X_seq.append(padded)
            y_reg.append(grp["next_cgpa"].iloc[i - 1])
            y_cls.append(grp["risk_label"].iloc[i - 1])

    return (
        np.array(X_seq,  dtype=np.float32),
        np.array(y_reg,  dtype=np.float32),
        np.array(y_cls,  dtype=np.int32),
    )


def prepare_single_student(student_row: pd.Series,
                            cgpa_records: pd.DataFrame,
                            static_scaler: StandardScaler,
                            seq_scaler: MinMaxScaler,
                            encoders: dict) -> dict:
    """
    Prepare features for a single student for live prediction.
    Called by the FastAPI endpoint.

    Args:
        student_row:   Single row from student_profiles
        cgpa_records:  All CGPA records for this student
        static_scaler: Fitted scaler from training
        seq_scaler:    Fitted sequence scaler from training
        encoders:      Fitted LabelEncoders from training

    Returns:
        {
            'X_static': scaled static features (1 × n_features),
            'X_seq':    scaled sequence (1 × MAX_SEQ_LEN × n_seq_features)
        }
    """
    cgpa = cgpa_records.sort_values(
        ["academic_year", "semester"]
    ).reset_index(drop=True)

    # Encode demographics
    def safe_encode(encoder, value, fallback=0):
        try:
            return encoder.transform([value])[0]
        except ValueError:
            return fallback

    gender_enc      = safe_encode(encoders["gender"],             student_row.get("gender", "male"))
    residential_enc = safe_encode(encoders["residential_status"], student_row.get("residential_status", "off-campus"))
    sponsorship_enc = safe_encode(encoders["sponsorship_type"],   student_row.get("sponsorship_type", "self-sponsored"))
    entry_enc       = safe_encode(encoders["entry_qualification"],student_row.get("entry_qualification", "WASSCE"))

    # Latest CGPA row
    last = cgpa.iloc[-1]
    n    = len(cgpa)

    cgpa_lag1   = cgpa["cumulative_gpa"].iloc[-2] if n >= 2 else last["cumulative_gpa"]
    cgpa_lag2   = cgpa["cumulative_gpa"].iloc[-3] if n >= 3 else cgpa_lag1
    cgpa_trend  = last["cumulative_gpa"] - cgpa_lag1
    sgpa_trend  = (cgpa["semester_gpa"].iloc[-1] - cgpa["semester_gpa"].iloc[-2]) if n >= 2 else 0

    # Static feature vector
    static_vec = np.array([[
        last["cumulative_gpa"],
        last["semester_gpa"],
        n,                              # sem_index
        last["level"],
        student_row.get("aggregate_score", 20),
        last["credits_attempted"],
        last["credits_earned"],
        last["courses_passed"],
        last["courses_failed"],
        gender_enc,
        residential_enc,
        sponsorship_enc,
        entry_enc,
        cgpa_lag1,
        cgpa_lag2,
        cgpa_trend,
        sgpa_trend,
    ]], dtype=np.float32)

    X_static = static_scaler.transform(static_vec)

    # Add sem_index — computed column not stored in DB
    cgpa["sem_index"] = range(1, len(cgpa) + 1)

    # Sequence feature matrix
    seq_vals = cgpa[SEQUENCE_FEATURES].values
    seq      = seq_vals[-MAX_SEQ_LEN:]
    padded   = np.zeros((MAX_SEQ_LEN, len(SEQUENCE_FEATURES)), dtype=np.float32)
    padded[-len(seq):] = seq

    flat       = padded.reshape(-1, len(SEQUENCE_FEATURES))
    flat_s     = seq_scaler.transform(flat)
    X_seq      = flat_s.reshape(1, MAX_SEQ_LEN, len(SEQUENCE_FEATURES))

    return {"X_static": X_static, "X_seq": X_seq}


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from pipeline.data_loader import load_all

    data = load_all()
    result = preprocess(data["students"], data["cgpa"])

    print()
    print("=== Preprocessor Output ===")
    print(f"Static train shape:   {result['X_train_static'].shape}")
    print(f"Static test shape:    {result['X_test_static'].shape}")
    print(f"Sequence train shape: {result['X_train_seq'].shape}")
    print(f"Sequence test shape:  {result['X_test_seq'].shape}")
    print(f"Class weights:        {result['class_weights']}")
    print(f"N classes:            {result['n_classes']}")
    print()
    print("Preprocessor working correctly.")