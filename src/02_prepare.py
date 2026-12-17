# Step 2: cut the data into 20 s windows, label them, split by time and normalize.
# Output: data/processed/windows.npz and data/processed/normalization.json
import json

import numpy as np
import pandas as pd

import config

SENSOR_COLS = [f"s{i}" for i in range(1, 17)]


def make_windows(sensors, labels, window, step):
    # Each window gets the label of its last second, so the model answers
    # "looking at the last 20 seconds, is there methane now?"
    X, y = [], []
    for end in range(window, len(sensors) + 1, step):
        X.append(sensors[end - window:end])
        y.append(labels[end - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int8)


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "downsampled.csv")
    sensors = df[SENSOR_COLS].to_numpy(dtype=np.float32)
    labels = (df["methane_ppm"] > 0).to_numpy().astype(np.int8)   # 1 = methane, 0 = no methane

    # Split by time BEFORE making windows, so no window has data from two sets.
    # A random split would put almost identical windows in train and test.
    n = len(df)
    i_train = int(n * config.TRAIN_FRAC)
    i_val = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    parts = {
        "train": (sensors[:i_train], labels[:i_train]),
        "val": (sensors[i_train:i_val], labels[i_train:i_val]),
        "test": (sensors[i_val:], labels[i_val:]),
    }

    # mean and std come only from the training part
    mean = parts["train"][0].mean(axis=0)
    std = parts["train"][0].std(axis=0) + 1e-6   # small number so I never divide by 0

    out = {}
    for name, (s, l) in parts.items():
        X, y = make_windows((s - mean) / std, l, config.WINDOW, config.STEP)
        out[f"X_{name}"], out[f"y_{name}"] = X, y
        print(f"{name}: {len(X):,} windows, methane in {y.mean():.1%}")

    np.savez_compressed(config.PROCESSED_DIR / "windows.npz", **out)
    # the board needs the same mean and std later
    with open(config.PROCESSED_DIR / "normalization.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(),
                   "window": config.WINDOW, "step": config.STEP}, f, indent=2)


if __name__ == "__main__":
    main()
