"""Step 6: record MQ-2 readings from the board, marking when gas is released.

Before running: upload firmware/mq2_logger to the board and CLOSE the Serial Monitor.

Run:
    python src/06_record_live.py /dev/cu.usbmodem5D2F0535201

While it runs:
    press ENTER  when you START releasing gas (unlit lighter near the sensor)
    press ENTER  again when you STOP
    press Ctrl+C to finish; the session is saved to data/live/session_<time>.csv

Record about 5 sessions of ~5 minutes each, with 4-6 gas releases per session
(5-10 seconds each) and at least a minute of clean air between them.
"""
import argparse
import csv
import sys
import threading
import time
from datetime import datetime

import serial

import config

LIVE_DIR = config.ROOT / "data" / "live"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LIVE_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"

    gas_on = threading.Event()
    stop = threading.Event()

    def keyboard():
        while not stop.is_set():
            try:
                sys.stdin.readline()
            except Exception:
                return
            if gas_on.is_set():
                gas_on.clear()
                print("\n>>> GAS OFF (clean air)\n")
            else:
                gas_on.set()
                print("\n>>> GAS ON  (releasing gas)\n")

    threading.Thread(target=keyboard, daemon=True).start()

    rows = []
    print(f"Recording to {out_path}")
    print("ENTER = toggle gas on/off,  Ctrl+C = stop and save\n")
    with serial.Serial(args.port, args.baud, timeout=2) as ser:
        start = time.time()
        try:
            while True:
                line = ser.readline().decode(errors="ignore").strip()
                if not line.startswith("D,"):
                    continue
                mv = float(line.split(",")[1])
                t = time.time() - start
                rows.append((round(t, 2), mv, int(gas_on.is_set())))
                state = "GAS" if gas_on.is_set() else "air"
                print(f"\r  t={t:6.1f}s   sensor={mv:6.0f} mV   [{state}]   ", end="", flush=True)
        except KeyboardInterrupt:
            pass
    stop.set()

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "sensor_mv", "gas_marker"])
        w.writerows(rows)
    n_gas = sum(r[2] for r in rows)
    print(f"\n\nSaved {len(rows)} readings ({len(rows) / 2 / 60:.1f} min, "
          f"{n_gas / 2:.0f} s marked as gas) to {out_path}")


if __name__ == "__main__":
    main()
