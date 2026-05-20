# WiFi-Based Indoor Positioning with NodeMCU ESP8266

## Overview

This project estimates a person's `(x, y)` position inside a classroom at
Concordia University using **WiFi RSSI fingerprinting** combined with classical
and neural-network machine learning models (kNN, MLP, Random Forest, Gradient
Boosting).

A NodeMCU ESP8266 scans nearby WiFi access points, filters to the campus SSIDs,
and streams the resulting `(SSID, BSSID, RSSI, channel)` tuples over USB serial
to a laptop running Python. The Python side either logs training data with a
known position label or predicts the live position from a trained model.

**Best result:** ~2.3 m median error with a small MLP, down from ~3 m with a
basic kNN on a static 9-point grid.

## Hardware

- **NodeMCU ESP8266** — the WiFi scanner. Connected to the laptop over USB serial.
- **Laptop running Python** — receives scans, trains models, and predicts position.

## How It Works

A two-phase fingerprinting system:

### Phase 1 — Offline data collection
Build a fingerprint database mapping `RSSI vector → (x, y)`:
- **Static 9-point grid** — stand at known points in the room and collect several
  scans per point.
- **Walking surveys** — walk a straight line between two known endpoints while
  scans stream in; each scan is interpolated to a position along the segment.
  Walking surveys give much denser coverage than static grids.

### Phase 2 — Online prediction
Use a trained model (kNN, MLP, Random Forest, or Gradient Boosting) to predict
`(x, y)` in real time from each new live scan.

The Arduino sketch filters to a whitelist of campus SSIDs and drops any AP weaker
than `-80 dBm` so the Python side only sees stable, useful signals.

## Project Structure

```
.
├── arduino/
│   ├── wifi_scanner.ino      Arduino sketch: filtered WiFi scanner
│   └── README.md
├── wifi_positioning.py       Standalone kNN positioning system
├── 1_collect_data.py         Training-data collector (walking surveys)
├── 2_train_mlp.py            Trains and compares MLP / Random Forest / Gradient Boosting / kNN
├── 3_predict_with_mlp.py     Real-time position prediction from the trained model
├── training_data.json        Fingerprint database
└── .gitignore
```

### File descriptions

- **`arduino/wifi_scanner.ino`** — ESP8266 sketch. Waits for a `SCAN` command on
  serial, runs `WiFi.scanNetworks()`, filters to the Concordia SSID whitelist
  (`Concordia Students`, `Concordia Staff`, `Concordia Guest`), drops anything
  weaker than `-80 dBm`, and emits each AP as
  `AP:<ssid>|<bssid>|<rssi>|<channel>` framed by `START:<count>` and `END`.

- **`wifi_positioning.py`** — Self-contained kNN positioning system. Reads scans
  over serial and predicts `(x, y)` using a k-nearest-neighbors lookup against
  the fingerprint database.

- **`1_collect_data.py`** — Interactive data collector with walking-survey
  support. You enter start and end coordinates, walk the path while the laptop
  scans continuously, and the script appends labelled samples to
  `training_data.json`.

- **`2_train_mlp.py`** — Trainer. Loads `training_data.json`, builds normalized
  RSSI feature vectors plus a missing/observed mask per AP, and compares MLP
  (PyTorch), Random Forest, Gradient Boosting, and kNN. Saves the chosen
  final model.

- **`3_predict_with_mlp.py`** — Real-time prediction. Loads the trained model,
  averages a few live scans, and prints predicted `(x, y)` continuously.

## Setup & Usage

### 1. Flash the Arduino sketch

1. Open `arduino/wifi_scanner.ino` in the Arduino IDE.
2. Install **ESP8266 board support** (Boards Manager → "esp8266 by ESP8266 Community").
3. Select the NodeMCU board and the correct serial port.
4. Upload.

### 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch scikit-learn pyserial numpy
```

### 3. Collect training data

```bash
python 1_collect_data.py
```

Enter the serial port, then for each path enter start `(x, y)` and end `(x, y)`
(in millimetres), press Enter to start walking, and press Enter again on
arrival. Repeat for many paths covering the room. Samples accumulate in
`training_data.json`.

### 4. Train

```bash
python 2_train_mlp.py
```

Compares all four model families and saves the winning model to disk.

### 5. Predict live

```bash
python 3_predict_with_mlp.py
```

Prints the predicted `(x, y)` for each new scan.

## Results

| Approach                         | Median error |
|----------------------------------|--------------|
| kNN, 9-point static grid         | ~3.0 m       |
| kNN, walking-survey data         | ~2.5 m       |
| MLP, small `[32 → 16]`           | **~2.3 m**   |
| MLP, large `[128 → 64 → 32 → 16]`| ~3.0 m (overfit) |
| Physical noise floor (RSSI jitter)| ~2.0 m      |

## Key Findings

- **Small MLP beats large MLP** with this much data — the bigger network
  overfits the modest training set.
- **Walking surveys ≫ static grids.** Continuous walking paths give much denser,
  more diverse coverage than scanning a few fixed points.
- **RSSI jitter caps accuracy.** At a single fixed spot the RSSI for one BSSID
  can swing by up to ~35 dBm scan-to-scan, which puts a hard ~2 m floor on what
  any model can do here.
- **Only 6–7 physical routers** are actually visible despite seeing ~25 unique
  BSSIDs — each router advertises multiple BSSIDs (per band / per SSID).

## Libraries

- **PyTorch** — MLP model.
- **scikit-learn** — Random Forest, Gradient Boosting, and the kNN baseline.
- **pyserial** — serial communication with the NodeMCU.
- **numpy** — feature vectors and math.
- **ESP8266WiFi.h** — Arduino-side WiFi scanning.
