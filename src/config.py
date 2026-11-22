"""Shared settings for the whole pipeline. Change values here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / "data" / "raw" / "ethylene_methane.txt"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Downsampling: the raw data is 100 Hz; we average it into 1 s bins.
BIN_SECONDS = 1.0

# Windowing (in seconds, i.e. in samples after downsampling to 1 Hz).
WINDOW = 20   # length of each input window
STEP = 5      # how far the window moves each time

# Time-based split (no shuffling, so the test set is "the future").
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10   # the remaining 0.20 is the test set

N_SENSORS = 16
SEED = 42
