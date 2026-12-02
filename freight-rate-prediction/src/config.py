"""Paths and constants shared across the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

TRAIN_CSV = DATA / "train_test.csv"
VALID_CSV = DATA / "validation.csv"
DEC_CSV = DATA / "december_chart_inputs.csv"
TEMPLATE_CSV = DATA / "validation_predictions_template.csv"

TARGET = "posted_rate"
SEED = 42

# Labels whose log-residual against a simple robust baseline exceeds this are
# treated as corrupted (the residual distribution has a clean gap between 0.3 and 0.5).
OUTLIER_LOG_THRESHOLD = 0.4
