# Settings used by all the scripts, so I only have to change them in one place.
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / "data" / "raw" / "ethylene_methane.txt"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# The raw data is 100 Hz. I average it into 1 second bins.
BIN_SECONDS = 1.0

# Window settings, in seconds (= samples after downsampling)
WINDOW = 20   # each input is the last 20 s
STEP = 5      # a new window every 5 s

# Split by time: first 70% train, next 10% validation, last 20% test
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10

N_SENSORS = 16
SEED = 42
