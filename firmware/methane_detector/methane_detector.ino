// Methane detector on the ESP32-S3 with TensorFlow Lite for Microcontrollers.
//
// The laptop (05_stream_to_board.py) sends one window at a time:
//   'W' + 20 x 16 raw sensor values as float32 (1280 bytes)
// The board normalizes it, runs the int8 model and answers with one line:
//   P,<methane probability>,<inference time in microseconds>
// The LED turns on when the probability is 0.5 or more.
//
// model_data.h and model_config.h are made by 04_quantize.py.
// Library: TensorFlowLite_ESP32 1.0.0, ESP32 Arduino core 2.0.17, board "ESP32S3 Dev Module".

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_config.h"

// the DevKitC-1 has an RGB LED, other ESP32 boards have a normal LED on pin 2
#ifdef RGB_BUILTIN
const int LED_PIN = RGB_BUILTIN;
#else
const int LED_PIN = 2;
#endif
const float THRESHOLD = 0.5f;

// all the memory the model uses while running comes from this array (16 KB is more than enough)
constexpr int kArenaSize = 16 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static tflite::MicroErrorReporter error_reporter;
static tflite::AllOpsResolver resolver;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static float window_buf[kWindow * kSensors];

// if something goes wrong in setup, keep printing the error and blink the LED
void fail(const char* msg) {
  bool on = false;
  while (true) {
    Serial.println(msg);
    on = !on;
    digitalWrite(LED_PIN, on ? HIGH : LOW);
    delay(200);
  }
}

// the Python script waits for this line. arena_used = RAM the model really needs
void printReady() {
  Serial.printf("READY arena_used=%u model_bytes=%u\n",
                (unsigned)interpreter->arena_used_bytes(), g_model_len);
}

void setup() {
  Serial.setRxBufferSize(2048);   // a window is 1281 bytes, the default buffer is too small
  Serial.begin(115200);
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
  if (input->type != kTfLiteInt8) fail("ERROR expected an int8 model");

  printReady();
}

void loop() {
  if (Serial.available() == 0) return;
  int c = Serial.read();
  if (c == '?') { printReady(); return; }   // the laptop asks if the board is ready
  if (c != 'W') return;                     // ignore anything else

  size_t need = sizeof(window_buf);
  size_t got = Serial.readBytes(reinterpret_cast<uint8_t*>(window_buf), need);
  if (got != need) {
    Serial.printf("E,short read %u/%u\n", (unsigned)got, (unsigned)need);
    return;
  }

  // normalize with the training mean and std, then quantize to int8
  for (int t = 0; t < kWindow; t++) {
    for (int s = 0; s < kSensors; s++) {
      int i = t * kSensors + s;
      float x = (window_buf[i] - kSensorMean[s]) / kSensorStd[s];
      int q = (int)lroundf(x / kInputScale) + kInputZeroPoint;
      input->data.int8[i] = (int8_t)constrain(q, -128, 127);
    }
  }

  // run the model and time it
  unsigned long t0 = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long dt = micros() - t0;
  if (status != kTfLiteOk) {
    Serial.println("E,invoke failed");
    return;
  }

  // output back to a probability: real = scale * (q - zero_point)
  float prob = (output->data.int8[0] - kOutputZeroPoint) * kOutputScale;
  digitalWrite(LED_PIN, prob >= THRESHOLD ? HIGH : LOW);
  Serial.printf("P,%.4f,%lu\n", prob, dt);
}
