"""House Prices - Advanced Regression Techniques (v2 pipeline)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
PREDS_DIR = REPORTS_DIR / "preds"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
FOLDS_PATH = REPORTS_DIR / "folds.csv"
EXPERIMENT_LOG_PATH = REPORTS_DIR / "experiment_log.csv"
ID2550_DECISION_PATH = REPORTS_DIR / "id2550_decision.md"
