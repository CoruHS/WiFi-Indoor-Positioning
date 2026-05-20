import serial
import serial.tools.list_ports
import time
import json
import math
import os
import pickle
import numpy as np

# ============================================
# FINAL kNN POSITION PREDICTOR
# ============================================
# Loads the final trained model from best_model.pkl.
# This is meant to work with the updated trainer where:
#   - final_train_on_all_data=True
#   - final_model_choice="kNN"
#   - features use normalized RSSI values + missing/observed mask
# ============================================

BEST_MODEL_FILE = "best_model.pkl"
METADATA_FILE = "mlp_metadata.json"  # optional fallback / info

SCANS_FOR_PREDICTION = 10
SERIAL_BAUD = 115200
SERIAL_TIMEOUT = 5


class NumpyKNNRegressor:
    """Must match the class name used in train.py.

    Pickle needs this class to exist when loading best_model.pkl if the final
    model was trained with the custom NumPy kNN from the updated trainer.
    """

    def __init__(self, n_neighbors=9):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.float32)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = []

        for row in X:
            distances = np.sqrt(np.sum((self.X_train - row) ** 2, axis=1))
            k = min(self.n_neighbors, len(distances))
            neighbor_idx = np.argpartition(distances, k - 1)[:k]
            neighbor_distances = distances[neighbor_idx]
            neighbor_targets = self.y_train[neighbor_idx]

            exact = neighbor_distances < 1e-9
            if np.any(exact):
                predictions.append(np.mean(neighbor_targets[exact], axis=0))
                continue

            weights = 1.0 / (neighbor_distances + 1e-6)
            pred = np.sum(neighbor_targets * weights[:, None], axis=0) / np.sum(weights)
            predictions.append(pred)

        return np.array(predictions, dtype=np.float32)

    def top_neighbors(self, X, top_n=5):
        """Return nearest neighbor info for debugging."""
        X = np.asarray(X, dtype=np.float32)
        row = X[0]
        distances = np.sqrt(np.sum((self.X_train - row) ** 2, axis=1))
        top_n = min(top_n, len(distances))
        idx = np.argpartition(distances, top_n - 1)[:top_n]
        idx = idx[np.argsort(distances[idx])]
        return [(int(i), float(distances[i]), self.y_train[i]) for i in idx]


# -----------------------------
# Feature handling: must match train.py
# -----------------------------

def normalize_rssi(rssi, rssi_min, rssi_max):
    clamped = max(rssi_min, min(rssi_max, rssi))
    return (clamped - rssi_min) / (rssi_max - rssi_min)


def build_feature_vector(rssi_dict, bssid_list, config):
    rssi_min = config.get("rssi_min", -90)
    rssi_max = config.get("rssi_max", -30)
    use_missing_mask = config.get("use_missing_mask", True)

    values = []
    mask = []

    for bssid in bssid_list:
        if bssid in rssi_dict:
            values.append(normalize_rssi(rssi_dict[bssid], rssi_min, rssi_max))
            mask.append(1.0)
        else:
            values.append(0.0)
            mask.append(0.0)

    if use_missing_mask:
        return np.array(values + mask, dtype=np.float32)
    return np.array(values, dtype=np.float32)


def load_final_model():
    if not os.path.exists(BEST_MODEL_FILE):
        raise FileNotFoundError(
            f"{BEST_MODEL_FILE} not found. Run train.py with final_train_on_all_data=True first."
        )

    with open(BEST_MODEL_FILE, "rb") as f:
        bundle = pickle.load(f)

    model = bundle.get("best_model")
    method = bundle.get("best_method", "Unknown")
    bssid_list = bundle.get("bssid_list")
    room = bundle.get("room")
    config = bundle.get("config", {})

    if model is None:
        all_models = bundle.get("all_models", {})
        model = all_models.get("kNN")
        method = "kNN"

    if model is None:
        raise RuntimeError("Could not find a model inside best_model.pkl")
    if bssid_list is None or room is None:
        raise RuntimeError("best_model.pkl is missing bssid_list or room metadata")

    return model, method, bssid_list, room, config


# -----------------------------
# Serial connection
# -----------------------------

def find_nodemcu_port():
    ports = serial.tools.list_ports.comports()
    print("\nAvailable serial ports:")

    for i, port in enumerate(ports):
        print(f"  {i + 1}. {port.device} - {port.description}")

    if len(ports) == 0:
        print("  No serial ports found!")
        return None

    if len(ports) == 1:
        print(f"\n  Auto-selecting: {ports[0].device}")
        return ports[0].device

    choice = input(f"\nSelect port (1-{len(ports)}): ").strip()
    try:
        return ports[int(choice) - 1].device
    except (ValueError, IndexError):
        print("Invalid port selection.")
        return None


def connect_to_nodemcu(port):
    print(f"\nConnecting to {port}...")
    ser = serial.Serial(port, SERIAL_BAUD, timeout=SERIAL_TIMEOUT)
    time.sleep(2)
    ser.flushInput()

    print("Waiting for NodeMCU...")
    start = time.time()

    while time.time() - start < 10:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line == "READY":
                print("NodeMCU is READY!\n")
                return ser
        time.sleep(0.1)

    print("NodeMCU connected; proceeding.\n")
    return ser


def do_scan(ser):
    ser.flushInput()
    ser.write(b"SCAN\n")

    results = {}
    ssid_map = {}
    start_time = time.time()

    while time.time() - start_time < 15:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()

            if line.startswith("AP:"):
                parts = line[3:].split("|")
                if len(parts) == 4:
                    ssid = parts[0]
                    bssid = parts[1]
                    rssi = int(parts[2])
                    results[bssid] = rssi
                    ssid_map[bssid] = ssid

            elif line == "END":
                return results, ssid_map

        time.sleep(0.05)

    return results, ssid_map


def collect_multiple_scans(ser, num_scans):
    """Take multiple scans and average RSSI values."""
    all_bssids = set()
    all_scans = []
    ssid_map = {}

    for i in range(num_scans):
        print(f"  Scan {i + 1}/{num_scans}...", end="", flush=True)
        results, names = do_scan(ser)
        print(f" {len(results)} APs")

        all_scans.append(results)
        all_bssids.update(results.keys())
        ssid_map.update(names)

        if i < num_scans - 1:
            time.sleep(0.8)

    averaged = {}
    for bssid in all_bssids:
        values = [scan[bssid] for scan in all_scans if bssid in scan]

        # Keep APs seen in at least 30% of scans.
        if len(values) >= num_scans * 0.3:
            averaged[bssid] = sum(values) / len(values)

    return averaged, ssid_map


# -----------------------------
# Prediction / display
# -----------------------------

def predict_position(model, rssi_dict, bssid_list, room, config):
    feature = build_feature_vector(rssi_dict, bssid_list, config)
    prediction = model.predict(np.array([feature], dtype=np.float32))[0]

    pred_x = float(prediction[0]) * room["width"]
    pred_y = float(prediction[1]) * room["height"]

    pred_x = max(0, min(room["width"], pred_x))
    pred_y = max(0, min(room["height"], pred_y))

    return pred_x, pred_y, feature


def show_prediction_map(x, y, room_w, room_h):
    grid_w = 30
    grid_h = 16

    gx = int((x / room_w) * (grid_w - 1))
    gy = (grid_h - 1) - int((y / room_h) * (grid_h - 1))
    gx = max(0, min(grid_w - 1, gx))
    gy = max(0, min(grid_h - 1, gy))

    print(f"\n  FRONT (y={room_h})")
    print(f"  ┌{'─' * grid_w}┐")

    for row in range(grid_h):
        line = "  │"
        for col in range(grid_w):
            line += "K" if row == gy and col == gx else " "
        line += "│"
        print(line)

    print(f"  └{'─' * grid_w}┘")
    print("  ORIGIN (0,0)         BACK (y=0)")
    print("  K = final trained kNN prediction")


def print_neighbor_debug(model, feature, room):
    if not hasattr(model, "top_neighbors"):
        return

    neighbors = model.top_neighbors(np.array([feature], dtype=np.float32), top_n=5)
    print("\n  Nearest training fingerprints:")

    for rank, (_, dist, target) in enumerate(neighbors, start=1):
        nx = float(target[0]) * room["width"]
        ny = float(target[1]) * room["height"]
        print(f"    {rank}. distance={dist:.4f}  coord=({nx:.0f}, {ny:.0f}) mm")


def prediction_mode(ser, model, method, bssid_list, room, config):
    print("\n" + "=" * 50)
    print("  FINAL kNN POSITION PREDICTION")
    print("=" * 50)
    print(f"\n  Loaded model method: {method}")
    print(f"  Trained APs: {len(bssid_list)}")
    print(f"  Feature size: {len(bssid_list) * (2 if config.get('use_missing_mask', True) else 1)}")
    print(f"  Room: {room['width']} mm × {room['height']} mm")

    if method != "kNN":
        print("\n  Warning: best_model.pkl says the saved best_method is not kNN.")
        print("  This script can still predict if the loaded model has .predict(),")
        print("  but set final_model_choice='kNN' in train.py if you specifically want kNN.\n")

    print("\n  Walk around the room.")
    print("  Press ENTER to scan.")
    print("  Type 'quit' to exit.\n")

    known_bssids = set(bssid_list)

    while True:
        user_input = input("  >> Press ENTER to predict (or 'quit'): ").strip()
        if user_input.lower() == "quit":
            break

        print("\n  Scanning; hold still...\n")
        current_rssi, _ = collect_multiple_scans(ser, SCANS_FOR_PREDICTION)

        if not current_rssi:
            print("  No WiFi found. Try again.\n")
            continue

        seen_known = len(set(current_rssi.keys()) & known_bssids)
        print(f"\n  Averaged APs: {len(current_rssi)}")
        print(f"  Known trained APs seen: {seen_known}/{len(bssid_list)}")

        if seen_known < 3:
            print("  Warning: very few known APs were seen, so this prediction may be bad.")

        pred_x, pred_y, feature = predict_position(model, current_rssi, bssid_list, room, config)

        print("\n  ╔════════════════════════════════════════════════╗")
        print("  ║          FINAL kNN POSITION PREDICTION         ║")
        print("  ╠════════════════════════════════════════════════╣")
        print(f"  ║  X = {pred_x:7.0f} mm   Y = {pred_y:7.0f} mm             ║")
        print(f"  ║  X = {pred_x / 1000:.2f} m     Y = {pred_y / 1000:.2f} m               ║")
        print("  ╚════════════════════════════════════════════════╝")

        print_neighbor_debug(model, feature, room)
        show_prediction_map(pred_x, pred_y, room["width"], room["height"])
        print()


def main():
    print("\n" + "=" * 50)
    print("  LOAD FINAL TRAINED kNN")
    print("=" * 50)

    try:
        model, method, bssid_list, room, config = load_final_model()
    except Exception as e:
        print(f"\n  ERROR loading model: {e}")
        return

    print(f"\n  Loaded {BEST_MODEL_FILE}")
    print(f"  Method: {method}")

    port = find_nodemcu_port()
    if not port:
        return

    ser = connect_to_nodemcu(port)
    if not ser:
        return

    try:
        prediction_mode(ser, model, method, bssid_list, room, config)
    finally:
        ser.close()
        print("\nConnection closed.")


if __name__ == "__main__":
    main()
