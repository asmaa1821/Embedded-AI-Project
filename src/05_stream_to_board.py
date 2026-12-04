"""Step 5: send the test windows to the ESP32 and measure on-board accuracy and speed.

Run (board plugged in, sketch uploaded, Serial Monitor CLOSED):
    python src/05_stream_to_board.py --list                 # show serial ports
    python src/05_stream_to_board.py /dev/cu.usbserial-0001  # your port from --list
    python src/05_stream_to_board.py PORT --limit 50          # quick test first

Output:
  results/05_board.json   on-board accuracy, F1, latency, RAM, agreement with the PC int8 model
"""
import argparse
import json
import time

import numpy as np
import serial
import serial.tools.list_ports
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

import config


def pc_int8_probs(X):
    """Run the same int8 model on the laptop, to check the board gives the same answers."""
    interp = tf.lite.Interpreter(model_path=str(config.MODELS_DIR / "methane_cnn_int8.tflite"))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    in_s, in_z = inp["quantization"]
    out_s, out_z = out["quantization"]
    probs = []
    for x in X:
        q = np.clip(np.round(x[np.newaxis] / in_s + in_z), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q)
        interp.invoke()
        probs.append((float(interp.get_tensor(out["index"])[0, 0]) - out_z) * out_s)
    return np.array(probs)


def wait_for_ready(ser, timeout=15):
    """Wait for the board's READY line. Opening the port usually restarts the ESP32;
    if it doesn't, we ask for the status by sending '?' every second."""
    end = time.time() + timeout
    ser.timeout = 1
    while time.time() < end:
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            ser.write(b"?")
            continue
        if line.startswith("READY"):
            info = dict(kv.split("=") for kv in line.split()[1:])
            return {k: int(v) for k, v in info.items()}
        if line.startswith("ERROR"):
            raise RuntimeError(f"Board reported: {line}")
    raise TimeoutError("No READY from the board. Is the sketch uploaded and the Serial Monitor closed?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", help="serial port, e.g. /dev/cu.usbserial-0001 or COM3")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--limit", type=int, default=None, help="only send the first N test windows")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    if args.list or not args.port:
        for p in serial.tools.list_ports.comports():
            print(f"{p.device:30s} {p.description}")
        if not args.port:
            print("\nRun again with the ESP32's port, e.g.  python src/05_stream_to_board.py /dev/cu.usbserial-0001")
        return

    d = np.load(config.PROCESSED_DIR / "windows.npz")
    X, y = d["X_test"], d["y_test"]
    if args.limit:
        X, y = X[:args.limit], y[:args.limit]

    # The saved windows are normalized; send RAW values so the board does its own normalization.
    norm = json.loads((config.PROCESSED_DIR / "normalization.json").read_text())
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)
    X_raw = (X * std + mean).astype("<f4")

    with serial.Serial(args.port, args.baud, timeout=5) as ser:
        info = wait_for_ready(ser)
        ser.timeout = 5
        print(f"Board ready: model {info['model_bytes'] / 1024:.2f} KB, "
              f"tensor arena (RAM) {info['arena_used'] / 1024:.2f} KB")

        probs, times = [], []
        start = time.time()
        for i, w in enumerate(X_raw):
            ser.write(b"W" + w.tobytes())
            line = ser.readline().decode(errors="ignore").strip()
            if not line.startswith("P,"):
                raise RuntimeError(f"Unexpected reply for window {i}: {line!r}")
            _, p, us = line.split(",")
            probs.append(float(p))
            times.append(int(us))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(X_raw)} windows sent")

    probs, times = np.array(probs), np.array(times)
    board_pred = (probs >= 0.5).astype(int)
    pc_pred = (pc_int8_probs(X) >= 0.5).astype(int)

    result = {
        "windows": int(len(y)),
        "accuracy": round(float(accuracy_score(y, board_pred)), 4),
        "f1": round(float(f1_score(y, board_pred, zero_division=0)), 4),
        "agreement_with_pc_int8": round(float((board_pred == pc_pred).mean()), 4),
        "inference_ms_mean": round(float(times.mean()) / 1000, 3),
        "inference_ms_max": round(float(times.max()) / 1000, 3),
        "arena_used_kb": round(info["arena_used"] / 1024, 2),
        "model_kb": round(info["model_bytes"] / 1024, 2),
        "total_seconds": round(time.time() - start, 1),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "05_board.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nOn-board results:")
    for k, v in result.items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
