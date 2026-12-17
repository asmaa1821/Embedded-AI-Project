// Live demo: MQ-2 gas sensor with a buzzer and LED alarm.
// This is a simple threshold alarm, not the neural network, because the MQ-2
// is a different sensor and I don't have training data for it yet.
//
// Wiring: MQ-2 AO -> 10k -> GPIO 4 -> 10k -> GND (halves the 5 V signal)
//         buzzer + -> GPIO 5, buzzer - -> GND
// Open the Serial Plotter at 115200 baud to see "sensor" and "alarm_level".

#ifdef RGB_BUILTIN
const int LED_PIN = RGB_BUILTIN;
#else
const int LED_PIN = 2;
#endif
const int SENSOR_PIN = 4;
const int BUZZER_PIN = 5;
const int BUZZER_CH = 0;          // PWM channel for the buzzer
const int BUZZER_HZ = 2000;       // beep sound at 2 kHz

const int SAMPLE_MS = 500;        // 2 readings per second
const int OVERSAMPLE = 32;        // each reading is the average of 32 ADC reads
const int WARMUP_SAMPLES = 20;    // first 10 s: learn the clean-air level

// alarm when the reading is this much above clean air.
// I started with 300 mV but the lighter gas never got that high, 60 mV worked.
const float RISE_MV = 60.0f;

// if the alarm stays on for 45 s, the clean-air level was probably wrong,
// so I take the current reading as the new clean-air level
const int MAX_ALARM_SAMPLES = 90;

float baseline = 0;
int samples = 0;
bool alarmOn = false;
int alarmSamples = 0;

void buzz(bool on) {
  ledcWriteTone(BUZZER_CH, on ? BUZZER_HZ : 0);
}

float readSensorMv() {
  uint32_t sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) sum += analogReadMilliVolts(SENSOR_PIN);
  return 2.0f * (float)sum / OVERSAMPLE;   // x2 because of the voltage divider
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  ledcSetup(BUZZER_CH, BUZZER_HZ, 8);
  ledcAttachPin(BUZZER_PIN, BUZZER_CH);
  buzz(false);
  delay(500);

  // two short beeps at the start so I know the buzzer and LED work
  for (int i = 0; i < 2; i++) {
    digitalWrite(LED_PIN, HIGH);
    buzz(true);
    delay(200);
    digitalWrite(LED_PIN, LOW);
    buzz(false);
    delay(200);
  }
}

void loop() {
  static unsigned long next = millis();
  static bool beepPhase = false;
  if ((long)(millis() - next) < 0) return;   // wait until the next 500 ms
  next += SAMPLE_MS;

  float mv = readSensorMv();
  samples++;

  if (samples <= WARMUP_SAMPLES) {
    // running average of the first 20 readings = clean-air level
    baseline += (mv - baseline) / samples;
  } else if (!alarmOn) {
    // let the clean-air level follow slow drift, but not while there is gas
    baseline = 0.995f * baseline + 0.005f * mv;
  }

  float level = baseline + RISE_MV;
  if (samples > WARMUP_SAMPLES) {
    if (!alarmOn && mv > level) alarmOn = true;
    // turn off only when it is back below half the rise (hysteresis, so it doesn't flicker)
    else if (alarmOn && mv < baseline + RISE_MV / 2) alarmOn = false;
  }

  alarmSamples = alarmOn ? alarmSamples + 1 : 0;
  if (alarmSamples > MAX_ALARM_SAMPLES) {
    baseline = mv;
    alarmOn = false;
    alarmSamples = 0;
    level = baseline + RISE_MV;
  }

  // beep on/off every reading while the alarm is on
  beepPhase = alarmOn ? !beepPhase : false;
  buzz(beepPhase);
  digitalWrite(LED_PIN, alarmOn ? HIGH : LOW);

  Serial.printf("sensor:%.0f,alarm_level:%.0f\n", mv, level);
}
