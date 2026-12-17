# Step 3: train the two baselines and the small 1D CNN, and test them on the test set.
# Output: models/methane_cnn.keras, results/03_metrics.json, results/03_training_curve.png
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
    # false alarm = clean air flagged as methane, missed = methane not flagged
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_alarm_rate": round(float(fp / (fp + tn)) if fp + tn else 0.0, 4),
        "missed_detection_rate": round(float(fn / (fn + tp)) if fn + tp else 0.0, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_model(window, n_sensors):
    # I kept the model very small on purpose so it fits on the ESP32 (1,081 parameters)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, n_sensors)),
        tf.keras.layers.Conv1D(8, 3, activation="relu"),
        tf.keras.layers.Conv1D(16, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),   # one number per filter, keeps it small
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),   # probability of methane
    ])


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(config.PROCESSED_DIR / "windows.npz")
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_va, y_va = d["X_val"], d["y_val"]
    X_te, y_te = d["X_test"], d["y_test"]
    results = {}

    # Baselines: they need flat input, so each window becomes 320 numbers
    flat = lambda X: X.reshape(len(X), -1)
    print("Training the baselines...")
    lr = LogisticRegression(max_iter=2000).fit(flat(X_tr), y_tr)
    results["logistic_regression"] = scores(y_te, lr.predict(flat(X_te)))

    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=config.SEED)
    rf.fit(flat(X_tr), y_tr)
    results["random_forest"] = scores(y_te, rf.predict(flat(X_te)))

    # The CNN
    model = build_model(X_tr.shape[1], X_tr.shape[2])
    model.summary()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    # The classes are not balanced, so I give the rarer class more weight
    pos = y_tr.mean()
    class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos} if 0 < pos < 1 else None

    # early stopping: stop when validation loss doesn't improve for 8 epochs, keep the best weights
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

    model.save(config.MODELS_DIR / "methane_cnn.keras")
    with open(config.RESULTS_DIR / "03_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # training curves (Figure 2 in the report)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "03_training_curve.png", dpi=120)

    print("\nTest results:")
    for name, r in results.items():
        print(f"{name:22s} acc {r['accuracy']:.3f}  F1 {r['f1']:.3f}  "
              f"false alarms {r['false_alarm_rate']:.3f}  missed {r['missed_detection_rate']:.3f}")


if __name__ == "__main__":
    main()
