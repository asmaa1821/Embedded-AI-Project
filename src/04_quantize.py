# Step 4: convert the CNN to TensorFlow Lite (float32 and int8), compare them,
# and write the two header files the ESP32 sketch needs.
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

import config

FIRMWARE_DIR = config.ROOT / "firmware" / "methane_detector"   # the Arduino sketch folder


def run_tflite(model_bytes, X):
    # runs a .tflite model on every window and returns the methane probabilities
    interp = tf.lite.Interpreter(model_content=model_bytes)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    probs = []
    for x in X:
        x = x[np.newaxis, ...]
        if inp["dtype"] == np.int8:
            # int8 model: turn the input into integers with q = x / scale + zero_point
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        interp.invoke()
        y = interp.get_tensor(out["index"])[0, 0]
        if out["dtype"] == np.int8:
            # and turn the output back into a probability
            scale, zero = out["quantization"]
            y = (float(y) - zero) * scale
        probs.append(float(y))
    return np.array(probs)


def evaluate(name, model_bytes, X, y):
    pred = (run_tflite(model_bytes, X) >= 0.5).astype(int)
    r = {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "size_kb": round(len(model_bytes) / 1024, 2),
    }
    print(f"{name:16s} acc {r['accuracy']:.4f}  F1 {r['f1']:.4f}  size {r['size_kb']:.2f} KB")
    return r, pred


def write_c_array(model_bytes, path):
    # the model goes into the sketch as a byte array, 12 bytes per line
    lines = [", ".join(f"0x{b:02x}" for b in model_bytes[i:i + 12])
             for i in range(0, len(model_bytes), 12)]
    path.write_text(
        "// made by src/04_quantize.py\n"
        "#pragma once\n\n"
        f"const unsigned int g_model_len = {len(model_bytes)};\n"
        "alignas(16) const unsigned char g_model[] = {\n  "
        + ",\n  ".join(lines) + "\n};\n"
    )


def main():
    FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(config.MODELS_DIR / "methane_cnn.keras")
    d = np.load(config.PROCESSED_DIR / "windows.npz")
    X_tr, X_te, y_te = d["X_train"], d["X_test"], d["y_test"]

    # float32 version, same numbers as Keras, just in TFLite format
    float_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()

    # full int8 version. The converter needs some example windows to find the
    # range of values in each layer (the representative dataset). I use 500 training windows.
    def representative_data():
        idx = np.random.default_rng(config.SEED).choice(len(X_tr), size=min(500, len(X_tr)), replace=False)
        for i in idx:
            yield [X_tr[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8     # input and output are int8 too
    conv.inference_output_type = tf.int8
    int8_bytes = conv.convert()

    (config.MODELS_DIR / "methane_cnn_float32.tflite").write_bytes(float_bytes)
    (config.MODELS_DIR / "methane_cnn_int8.tflite").write_bytes(int8_bytes)

    # compare all versions on the test set
    keras_pred = (model.predict(X_te, verbose=0).ravel() >= 0.5).astype(int)
    print(f"{'Keras float32':16s} acc {accuracy_score(y_te, keras_pred):.4f}  F1 {f1_score(y_te, keras_pred):.4f}")
    r_float, _ = evaluate("TFLite float32", float_bytes, X_te, y_te)
    r_int8, int8_pred = evaluate("TFLite int8", int8_bytes, X_te, y_te)

    agree = float((int8_pred == keras_pred).mean())
    print(f"int8 and the original model agree on {agree:.2%} of the test windows")
    print(f"the file is {r_float['size_kb'] / r_int8['size_kb']:.1f}x smaller")

    with open(config.RESULTS_DIR / "04_quantization.json", "w") as f:
        json.dump({"tflite_float32": r_float, "tflite_int8": r_int8,
                   "int8_agreement_with_keras": round(agree, 4)}, f, indent=2)

    # header files for the ESP32
    write_c_array(int8_bytes, FIRMWARE_DIR / "model_data.h")

    # model_config.h has the normalization values and the scale / zero point of input and output
    interp = tf.lite.Interpreter(model_content=int8_bytes)
    in_scale, in_zero = interp.get_input_details()[0]["quantization"]
    out_scale, out_zero = interp.get_output_details()[0]["quantization"]
    norm = json.loads((config.PROCESSED_DIR / "normalization.json").read_text())
    fmt = lambda v: ", ".join(f"{x:.6f}f" for x in v)
    (FIRMWARE_DIR / "model_config.h").write_text(
        "// made by src/04_quantize.py\n"
        "#pragma once\n\n"
        f"constexpr int kWindow = {norm['window']};\n"
        f"constexpr int kSensors = {config.N_SENSORS};\n\n"
        f"constexpr float kSensorMean[kSensors] = {{{fmt(norm['mean'])}}};\n"
        f"constexpr float kSensorStd[kSensors]  = {{{fmt(norm['std'])}}};\n\n"
        f"constexpr float kInputScale = {in_scale:.8f}f;\n"
        f"constexpr int   kInputZeroPoint = {in_zero};\n"
        f"constexpr float kOutputScale = {out_scale:.8f}f;\n"
        f"constexpr int   kOutputZeroPoint = {out_zero};\n"
    )


if __name__ == "__main__":
    main()
