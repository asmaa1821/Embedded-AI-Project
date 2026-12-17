# TinyML for Methane Leak Detection

ARI5007 Embedded AI term project (Bahçeşehir University, Fall 2026-2027), Asmaa Abdelgawad.

A small 1D CNN (1,081 parameters) detects methane from 16 metal-oxide gas sensors. I quantized it to int8 with TensorFlow Lite and ran it on an ESP32-S3 with TensorFlow Lite for Microcontrollers. There is also a live demo with a real MQ-2 sensor, a buzzer and an LED.

## Results (1,668 test windows)

| Model | Accuracy | F1 |
| --- | --- | --- |
| Logistic regression (laptop) | 94.7% | 0.910 |
| Random forest (laptop) | 78.1% | 0.721 |
| 1D CNN float32 (laptop) | 92.9% | 0.881 |
| 1D CNN int8 (laptop) | 92.7% | 0.877 |
| 1D CNN int8 (ESP32-S3) | 92.8% | 0.878 |

On the ESP32-S3: 8.2 ms per prediction, 2.2 KB of RAM (tensor arena), 7.27 KB model. The board and the laptop's int8 model agree on 99.5% of the test windows.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The raw dataset is not in the repo because it is about 600 MB. Download `ethylene_methane.txt` from the UCI dataset below and put it in `data/raw/`. The processed files are already in `data/processed/`, so you can also start from step 3.

## Run

From the project folder, in order:

```bash
python src/01_explore.py           # 100 Hz -> 1 Hz, plot the first hour
python src/02_prepare.py           # 20 s windows, labels, time-based split, normalization
python src/03_train.py             # baselines + 1D CNN, test results
python src/04_quantize.py          # TFLite float32 and int8, writes the ESP32 header files
python src/05_stream_to_board.py PORT   # send the test windows to the board (Serial Monitor closed)
```

## ESP32-S3

- `firmware/methane_detector/`: runs the int8 model. Arduino IDE 2, ESP32 Arduino core 2.0.17, library TensorFlowLite_ESP32 1.0.0, board "ESP32S3 Dev Module".
- `live-demo/firmware/mq2_alarm/`: the live demo. The MQ-2 output goes through a 2 x 10 kΩ voltage divider to GPIO 4, and the buzzer is on GPIO 5. This is a threshold alarm (60 mV above the clean-air level), not the neural network, because the MQ-2 is a different sensor from the dataset. Open the Serial Plotter at 115200 baud to watch it.

## Folders

## Dataset

J. Fonollosa, S. Sheik, R. Huerta and S. Marco, "Gas sensor array under dynamic gas mixtures," UCI Machine Learning Repository, 2015. doi:10.24432/C5WP4C
