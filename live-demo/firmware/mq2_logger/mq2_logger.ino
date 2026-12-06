// MQ-2 logger: reads the gas sensor twice per second and prints the voltage.
//
// Wiring (see the wiring diagram): MQ-2 AO -> 10k -> GPIO 4, GPIO 4 -> 10k -> GND.
// The two resistors halve the signal, so the sketch multiplies by 2 to get
// the sensor's real output voltage.
//
// Output, one line every 500 ms:   D,<sensor millivolts>
// Use it three ways:
//   - Tools > Serial Plotter (115200 baud) to watch the reading live
//   - during burn-in, just leave it running
//   - src/06_record_live.py records these lines to a file for training

const int SENSOR_PIN = 4;          // GPIO 4 (ADC1)
const int SAMPLE_MS = 500;         // 2 readings per second
const int OVERSAMPLE = 32;         // average 32 quick reads to reduce noise

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  delay(500);
  Serial.println("MQ2_LOGGER");
}

void loop() {
  static unsigned long next = millis();
  if ((long)(millis() - next) < 0) return;
  next += SAMPLE_MS;

  uint32_t sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) sum += analogReadMilliVolts(SENSOR_PIN);
  float sensor_mv = 2.0f * (float)sum / OVERSAMPLE;   // undo the 2:1 divider

  Serial.printf("D,%.0f\n", sensor_mv);
}
