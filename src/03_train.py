"""Step 3: train baselines and a small neural network, then evaluate on the test set.

Run:  python src/03_train.py   (after 02_prepare.py)
Output:
  models/methane_cnn.keras        the trained model (used in Phase 3 for quantization)
  results/03_metrics.json         all scores, for the report's results table
  results/03_training_curve.png   loss/accuracy over epochs
"""
import json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config

tf.random.set_seed(config.SEED)
np.random.seed(config.SEED)


def scores(y_true, y_pred):
    """Accuracy, F1, false alarm rate and missed detection rate."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_alarm_rate": round(float(fp / (fp + tn)) if fp + tn else 0.0, 4),
        "missed_detection_rate": round(float(fn / (fn + tp)) if fn + tp else 0.0, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_model(window, n_sensors):
    """A deliberately tiny 1D CNN, small enough for a microcontroller."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, n_sensors)),
        tf.keras.layers.Conv1D(8, 3, activation="relu"),
        tf.keras.layers.Conv1D(16, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(config.PROCESSED_DIR / "windows.npz")
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_va, y_va = d["X_val"], d["y_val"]
    X_te, y_te = d["X_test"], d["y_test"]
    results = {}

    # --- Baselines (flattened windows) ---------------------------------------
    flat = lambda X: X.reshape(len(X), -1)
    print("Training baselines...")
    lr = LogisticRegression(max_iter=2000).fit(flat(X_tr), y_tr)
    results["logistic_regression"] = scores(y_te, lr.predict(flat(X_te)))

    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=config.SEED)
    rf.fit(flat(X_tr), y_tr)
    results["random_forest"] = scores(y_te, rf.predict(flat(X_te)))

    # --- Small 1D CNN ---------------------------------------------------------
    model = build_model(X_tr.shape[1], X_tr.shape[2])
    model.summary()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    # Give the rarer class more weight so the model doesn't just predict the majority.
    pos = y_tr.mean()
    class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos} if 0 < pos < 1 else None

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=100,
        batch_size=64,
        class_weight=class_weight,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
        verbose=2,
    )

    y_pred = (model.predict(X_te, verbose=0).ravel() >= 0.5).astype(int)
    results["cnn_float32"] = scores(y_te, y_pred)
    results["cnn_float32"]["parameters"] = int(model.count_params())

    model_path = config.MODELS_DIR / "methane_cnn.keras"
    model.save(model_path)

    # --- Save results ---------------------------------------------------------
    with open(config.RESULTS_DIR / "03_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "03_training_curve.png", dpi=120)

    print("\nTest-set results:")
    print(f"{'model':22s} {'acc':>7s} {'F1':>7s} {'false alarm':>12s} {'missed':>8s}")
    for name, r in results.items():
        print(f"{name:22s} {r['accuracy']:7.3f} {r['f1']:7.3f} "
              f"{r['false_alarm_rate']:12.3f} {r['missed_detection_rate']:8.3f}")
    print(f"\nModel saved to {model_path} ({results['cnn_float32']['parameters']:,} parameters)")


if __name__ == "__main__":
    main()
