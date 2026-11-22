"""Step 2: turn the downsampled data into labeled windows for training.

Run:  python src/02_prepare.py   (after 01_explore.py)
Output:
  data/processed/windows.npz          X_train, y_train, X_val, y_val, X_test, y_test
  data/processed/normalization.json   mean/std per sensor (the board needs these later)
"""
import json

import numpy as np
import pandas as pd

import config

SENSOR_COLS = [f"s{i}" for i in range(1, 17)]


def make_windows(sensors, labels, window, step):
    """Cut a (time, sensors) array into overlapping windows.

    Each window is labeled by its LAST time step, so the model answers:
    "given the last `window` seconds, is methane present right now?"
    """
    X, y = [], []
    for end in range(window, len(sensors) + 1, step):
        X.append(sensors[end - window:end])
        y.append(labels[end - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int8)


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "downsampled.csv")
    sensors = df[SENSOR_COLS].to_numpy(dtype=np.float32)
    labels = (df["methane_ppm"] > 0).to_numpy().astype(np.int8)

    # 1) Split by TIME before windowing, so no window crosses two sets.
    n = len(df)
    i_train = int(n * config.TRAIN_FRAC)
    i_val = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    parts = {
        "train": (sensors[:i_train], labels[:i_train]),
        "val": (sensors[i_train:i_val], labels[i_train:i_val]),
        "test": (sensors[i_val:], labels[i_val:]),
    }

    # 2) Normalization from the TRAINING part only (no peeking at test data).
    mean = parts["train"][0].mean(axis=0)
    std = parts["train"][0].std(axis=0) + 1e-6

    out = {}
    for name, (s, l) in parts.items():
        X, y = make_windows((s - mean) / std, l, config.WINDOW, config.STEP)
        out[f"X_{name}"], out[f"y_{name}"] = X, y
        print(f"{name:5s}: {len(X):6,} windows, shape {X.shape[1:]}, methane in {y.mean():.1%}")

    np.savez_compressed(config.PROCESSED_DIR / "windows.npz", **out)
    with open(config.PROCESSED_DIR / "normalization.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(),
                   "window": config.WINDOW, "step": config.STEP}, f, indent=2)

    print(f"\nSaved windows and normalization values to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
