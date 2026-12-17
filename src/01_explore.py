# Step 1: load the raw UCI file, average it to 1 reading per second, and plot the first hour.
# Output: data/processed/downsampled.csv and results/01_overview.png
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config

COLUMNS = ["time", "methane_ppm", "ethylene_ppm"] + [f"s{i}" for i in range(1, 17)]


def load_and_downsample():
    # The file is about 600 MB, so I read it in chunks instead of all at once.
    if not config.RAW_FILE.exists():
        raise FileNotFoundError(f"Could not find {config.RAW_FILE}, put ethylene_methane.txt in data/raw/")

    sums, counts = None, None
    reader = pd.read_csv(
        config.RAW_FILE,
        sep=r"\s+",
        skiprows=1,          # the header line has a different format, so I skip it
        header=None,
        names=COLUMNS,
        dtype=np.float64,
        chunksize=500_000,
    )
    for i, chunk in enumerate(reader):
        # which 1-second bin each row belongs to
        chunk["bin"] = np.floor(chunk["time"] / config.BIN_SECONDS).astype(np.int64)
        g = chunk.groupby("bin")
        s, c = g.sum(), g.size()
        # a bin can be split between two chunks, so I keep sums and counts and divide at the end
        sums = s if sums is None else sums.add(s, fill_value=0)
        counts = c if counts is None else counts.add(c, fill_value=0)
        print(f"chunk {i + 1} done ({len(chunk):,} rows)")

    return sums.div(counts, axis=0).reset_index(drop=True)


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading the data (takes a minute or two)...")
    df = load_and_downsample()
    out = config.PROCESSED_DIR / "downsampled.csv"
    df.to_csv(out, index=False)

    # a few numbers to understand the data
    hours = (df["time"].iloc[-1] - df["time"].iloc[0]) / 3600
    print(f"\n{len(df):,} rows saved, {hours:.1f} hours of data")
    print(f"methane present {(df['methane_ppm'] > 0).mean():.1%} of the time")
    print(f"ethylene present {(df['ethylene_ppm'] > 0).mean():.1%} of the time")
    print(df[[f"s{i}" for i in range(1, 17)]].describe().loc[["min", "mean", "max"]].round(1).T)

    # Plot the first hour so you can see how the sensors react
    part = df[df["time"] <= df["time"].iloc[0] + 3600]
    t = (part["time"] - part["time"].iloc[0]) / 60

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, part["methane_ppm"], label="Methane (ppm)")
    axes[0].plot(t, part["ethylene_ppm"], label="Ethylene (ppm)")
    axes[0].set_ylabel("Concentration")
    axes[0].legend(loc="upper right")
    axes[0].set_title("First hour of the recording")

    # sensors 1, 3, 5 and 7 are one of each of the four TGS types
    for i in (1, 3, 5, 7):
        axes[1].plot(t, part[f"s{i}"], label=f"Sensor {i}")
    axes[1].set_ylabel("Sensor reading")
    axes[1].legend(loc="upper right", ncol=4)

    axes[2].fill_between(t, 0, (part["methane_ppm"] > 0).astype(int), step="post", alpha=0.5)
    axes[2].set_ylabel("Label (methane?)")
    axes[2].set_xlabel("Time (minutes)")
    axes[2].set_yticks([0, 1])

    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "01_overview.png", dpi=120)


if __name__ == "__main__":
    main()
