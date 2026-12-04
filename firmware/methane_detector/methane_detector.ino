// Methane detector: runs the int8 TinyML model on an ESP32.
//
// How it works:
//   The laptop (src/05_stream_to_board.py) sends one window at a time over USB:
//     1 byte 'W'  +  20 x 16 float32 raw sensor values (1280 bytes)
//   The board normalizes the window, runs the model and replies with one line:
//     P,<methane probability>,<inference time in microseconds>
//   The built-in LED turns on when methane is detected.
//
// Needs, in the same folder: model_data.h and model_config.h
// (both created by src/04_quantize.py).
// Library: "TensorFlowLite_ESP32" (Arduino Library Manager).

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_config.h"

const int LED_PIN = 2;              // built-in LED on most ESP32 DevKit boards
const float THRESHOLD = 0.5f;       // probability above this = "methane"

constexpr int kArenaSize = 16 * 1024;   // working memory for the model
alignas(16) static uint8_t tensor_arena[kArenaSize];

static tflite::MicroErrorReporter error_reporter;
static tflite::AllOpsResolver resolver;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static float window_buf[kWindow * kSensors];

void fail(const char* msg) {
  // Blink fast forever so a setup problem is visible even without the Serial Monitor.
  while (true) {
    Serial.println(msg);
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    delay(200);
  }
}

void printReady();

void setup() {
  Serial.setRxBufferSize(2048);     // must come before Serial.begin
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  delay(500);

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) fail("ERROR model schema version mismatch");

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize, &error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) fail("ERROR AllocateTensors failed (arena too small?)");

  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input->type != kTfLiteInt8) fail("ERROR expected an int8 model");

  printReady();
}

// The Python script waits for this line (it also asks for it by sending '?').
// arena_used = the RAM the model needs while running.
void printReady() {
  Serial.printf("READY arena_used=%u model_bytes=%u\n",
                (unsigned)interpreter->arena_used_bytes(), g_model_len);
}

void loop() {
  if (Serial.available() == 0) return;
  int c = Serial.read();
  if (c == '?') { printReady(); return; }    // status request from the laptop
  if (c != 'W') return;                      // skip anything that isn't a window header

  size_t need = sizeof(window_buf);
  size_t got = Serial.readBytes(reinterpret_cast<uint8_t*>(window_buf), need);
  if (got != need) {
    Serial.printf("E,short read %u/%u\n", (unsigned)got, (unsigned)need);
    return;
  }

  // Normalize (same mean/std as training), then quantize to int8.
  for (int t = 0; t < kWindow; t++) {
    for (int s = 0; s < kSensors; s++) {
      int i = t * kSensors + s;
      float x = (window_buf[i] - kSensorMean[s]) / kSensorStd[s];
      int q = (int)lroundf(x / kInputScale) + kInputZeroPoint;
      input->data.int8[i] = (int8_t)constrain(q, -128, 127);
    }
  }

  unsigned long t0 = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long dt = micros() - t0;
  if (status != kTfLiteOk) {
    Serial.println("E,invoke failed");
    return;
  }

  float prob = (output->data.int8[0] - kOutputZeroPoint) * kOutputScale;
  digitalWrite(LED_PIN, prob >= THRESHOLD ? HIGH : LOW);
  Serial.printf("P,%.4f,%lu\n", prob, dt);
}
