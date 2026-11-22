# TinyML for Methane Leak Detection

ARI5007 Embedded AI term project. A small neural network that detects methane from MOX gas-sensor readings, quantized to 8 bits and deployed on a microcontroller.

## Setup

1. Create a virtual environment and install the packages:

   ```bash
   python -m venv .venv
   # Windows:      .venv\Scripts\activate
   # Mac / Linux:  source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Put `ethylene_methane.txt` from the UCI dataset into `data/raw/`.

## Run (Phase 2)

Run these from the project folder, in order:

```bash
python src/01_explore.py    # downsample 100 Hz -> 1 Hz, print stats, plot
python src/02_prepare.py    # cut into 20 s windows, label, split by time, normalize
python src/03_train.py      # baselines + small 1D CNN, test-set metrics
```

## Folder layout

```
src/        code (settings live in src/config.py)
data/raw/   the original dataset (not uploaded to GitHub)
data/processed/   generated files
models/     trained models
results/    plots and metrics for the report
```

## Dataset

J. Fonollosa, "Gas sensor array under dynamic gas mixtures," UCI Machine Learning Repository, 2015. doi:10.24432/C5WP4C
