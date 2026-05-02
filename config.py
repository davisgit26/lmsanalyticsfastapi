"""
config.py
=========
Central configuration for the LMS Analytics ML API.
Uses the same variable names as Laravel .env for consistency.

Your .env file should contain:
    DB_HOST=127.0.0.1
    DB_PORT=3306
    DB_DATABASE=lms_db
    DB_USERNAME=root
    DB_PASSWORD=
"""

import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# ─── Database ─────────────────────────────────────────────────────────────────
# Variable names match Laravel .env exactly
DB_HOST     = os.getenv("DB_HOST",     "127.0.0.1")
DB_PORT     = int(os.getenv("DB_PORT", "3306"))
DB_DATABASE = os.getenv("DB_DATABASE", "lms_db")
DB_USERNAME = os.getenv("DB_USERNAME", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

# SQLAlchemy connection string
DATABASE_URL = (
    f"mysql+pymysql://{DB_USERNAME}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_DATABASE}"
)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR      = os.path.join(BASE_DIR, "results")

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,      exist_ok=True)

# ─── Model Settings ───────────────────────────────────────────────────────────
MAX_SEQ_LEN   = 6    # how many past semesters LSTM/BiLSTM looks back
MIN_SEMESTERS = 2    # minimum semesters needed for training

# Risk thresholds based on Ghanaian grading system
# CGPA < 1.5  → High Risk   → red traffic light
# CGPA < 2.5  → Medium Risk → amber traffic light
# CGPA >= 2.5 → Low Risk    → green traffic light
RISK_THRESHOLDS = {
    "high":   1.5,
    "medium": 2.5,
}

# ─── API Settings ─────────────────────────────────────────────────────────────
# Port 8001 — Laravel runs on 8000, Python API runs on 8001
API_HOST    = os.getenv("API_HOST", "0.0.0.0")
API_PORT    = int(os.getenv("API_PORT", "8001"))
API_VERSION = "v1"
API_PREFIX  = f"/api/{API_VERSION}"