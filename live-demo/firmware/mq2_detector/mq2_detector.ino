// Live gas detector: reads the MQ-2 and runs the int8 model on the ESP32-S3.
//
// Needs, in this folder: model_data.h and model_config.h (created by src/07_train_live.py).
// Same wiring as mq2_logger. The LED lights up when the model detects gas.
//
// Output, one line every 500 ms (watch it in the Serial Monitor or Serial Plotter):
//   L,<sensor millivolts>,<gas probability>,<inference microseconds>

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_config.h"

#ifdef RGB_BUILTIN
const int LED_PIN = RGB_BUILTIN;
#else
const int LED_PIN = 2;
#endif
const int SENSOR_PIN = 4;
const int OVERSAMPLE = 32;
const float THRESHOLD = 0.5f;

constexpr int kArenaSize = 8 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static tflite::MicroErrorReporter error_reporter;
static tflite::AllOpsResolver resolver;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static float history[kWindow];   // last kWindow readings, oldest first
static int filled = 0;

void fail(const char* msg) {
  bool on = false;
  while (true) {
    Serial.println(msg);
    on = !on;
    digitalWrite(LED_PIN, on ? HIGH : LOW);
    delay(200);
  }
}

float readSensorMv() {
  uint32_t sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) sum += analogReadMilliVolts(SENSOR_PIN);
  return 2.0f * (float)sum / OVERSAMPLE;   // undo the 2:1 divider
}

int8_t quantize(float x) {
  int q = (int)lroundf(x / kInputScale) + kInputZeroPoint;
  return (int8_t)constrain(q, -128, 127);
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(LED_PIN, OUTPUT);
  delay(500);

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) fail("ERROR model schema version mismatch");
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize, &error_reporter);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) fail("ERROR AllocateTensors failed");
  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.printf("READY arena_used=%u model_bytes=%u\n",
                (unsigned)interpreter->arena_used_bytes(), g_model_len);
}

void loop() {
  static unsigned long next = millis();
  if ((long)(millis() - next) < 0) return;
  next += kSampleMs;

  float mv = readSensorMv();

  // Shift the history window and add the new reading at the end.
  if (filled < kWindow) {
    history[filled++] = mv;
  } else {
    for (int i = 1; i < kWindow; i++) history[i - 1] = history[i];
    history[kWindow - 1] = mv;
  }
  if (filled < kWindow) {            // still collecting the first 5 seconds
    Serial.printf("L,%.0f,-1,0\n", mv);
    return;
  }

  // Two features per reading: level, and change since the start of the window.
  for (int i = 0; i < kWindow; i++) {
    input->data.int8[i * 2]     = quantize((history[i] - kMvMean) / kMvStd);
    input->data.int8[i * 2 + 1] = quantize((history[i] - history[0]) / kDeltaStd);
  }

  unsigned long t0 = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("E,invoke failed");
    return;
  }
  unsigned long dt = micros() - t0;

  float prob = (output->data.int8[0] - kOutputZeroPoint) * kOutputScale;
  digitalWrite(LED_PIN, prob >= THRESHOLD ? HIGH : LOW);
  Serial.printf("L,%.0f,%.3f,%lu\n", mv, prob, dt);
}
