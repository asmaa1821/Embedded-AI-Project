"""Step 1: load the raw data, downsample it to 1 Hz, and plot it.

Run:  python src/01_explore.py
Output:
  data/processed/downsampled.csv   (about 43,000 rows instead of 4.2 million)
  results/01_overview.png          (sensors vs. gas concentrations)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config

COLUMNS = ["time", "methane_ppm", "ethylene_ppm"] + [f"s{i}" for i in range(1, 17)]


def load_and_downsample():
    """Read the ~600 MB file in chunks and average it into 1-second bins."""
    if not config.RAW_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {config.RAW_FILE}\n"
            "Put ethylene_methane.txt inside data/raw/ (see README)."
        )

    sums, counts = None, None
    reader = pd.read_csv(
        config.RAW_FILE,
        sep=r"\s+",
        skiprows=1,          # the header line has a different format, so skip it
        header=None,
        names=COLUMNS,
        dtype=np.float64,
        chunksize=500_000,
    )
    for i, chunk in enumerate(reader):
        chunk["bin"] = np.floor(chunk["time"] / config.BIN_SECONDS).astype(np.int64)
        g = chunk.groupby("bin")
        s, c = g.sum(), g.size()
        sums = s if sums is None else sums.add(s, fill_value=0)
        counts = c if counts is None else counts.add(c, fill_value=0)
        print(f"  read chunk {i + 1} ({len(chunk):,} rows)")

    df = sums.div(counts, axis=0).reset_index(drop=True)
    return df


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and downsampling (this takes a minute or two)...")
    df = load_and_downsample()
    out = config.PROCESSED_DIR / "downsampled.csv"
    df.to_csv(out, index=False)

    hours = (df["time"].iloc[-1] - df["time"].iloc[0]) / 3600
    methane_on = (df["methane_ppm"] > 0).mean()
    ethylene_on = (df["ethylene_ppm"] > 0).mean()
    print(f"\nSaved {len(df):,} rows to {out}")
    print(f"Duration: {hours:.1f} hours")
    print(f"Methane present:  {methane_on:.1%} of the time")
    print(f"Ethylene present: {ethylene_on:.1%} of the time")
    print("\nSensor value ranges:")
    print(df[[f"s{i}" for i in range(1, 17)]].describe().loc[["min", "mean", "max"]].round(1).T)

    # Plot the first hour so the sensor reactions are visible.
    part = df[df["time"] <= df["time"].iloc[0] + 3600]
    t = (part["time"] - part["time"].iloc[0]) / 60

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, part["methane_ppm"], label="Methane (ppm)")
    axes[0].plot(t, part["ethylene_ppm"], label="Ethylene (ppm)")
    axes[0].set_ylabel("Concentration")
    axes[0].legend(loc="upper right")
    axes[0].set_title("First hour of the recording")

    # Sensor order in the file: TGS2602, TGS2602, TGS2600, TGS2600, TGS2610, TGS2610,
    # TGS2620, TGS2620, then the same 8 again. So 1, 3, 5, 7 are one of each type.
    for i in (1, 3, 5, 7):
        axes[1].plot(t, part[f"s{i}"], label=f"Sensor {i}")
    axes[1].set_ylabel("Sensor reading")
    axes[1].legend(loc="upper right", ncol=4)

    axes[2].fill_between(t, 0, (part["methane_ppm"] > 0).astype(int), step="post", alpha=0.5)
    axes[2].set_ylabel("Label (methane?)")
    axes[2].set_xlabel("Time (minutes)")
    axes[2].set_yticks([0, 1])

    plt.tight_layout()
    plot_path = config.RESULTS_DIR / "01_overview.png"
    plt.savefig(plot_path, dpi=120)
    print(f"\nPlot saved to {plot_path}")


if __name__ == "__main__":
    main()
