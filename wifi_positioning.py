import serial
import serial.tools.list_ports
import time
import json
import os

# ============================================
# MLP TRAINING DATA COLLECTOR
# ============================================
# Collects MANY scans per point (not averaged).
# Each scan becomes one training sample.
# 9 points x 30 scans = 270 samples for MLP
# ============================================

ROOM_WIDTH = 6870
ROOM_HEIGHT = 8220

COLLECTION_POINTS = {
    1: {"name": "Back-Left (Origin)",    "x": 0,    "y": 0},
    2: {"name": "Back-Center",           "x": 3435, "y": 0},
    3: {"name": "Back-Right",            "x": 6870, "y": 0},
    4: {"name": "Mid-Left",             "x": 0,    "y": 4110},
    5: {"name": "Center",               "x": 3435, "y": 4110},
    6: {"name": "Mid-Right",            "x": 6870, "y": 4110},
    7: {"name": "Front-Left",           "x": 0,    "y": 8220},
    8: {"name": "Front-Center",         "x": 3435, "y": 8220},
    9: {"name": "Front-Right",          "x": 6870, "y": 8220},
}

SCANS_PER_POINT = 30   # more = better MLP training
TRAINING_DATA_FILE = "training_data.json"


def find_nodemcu_port():
    ports = serial.tools.list_ports.comports()
    print("\nAvailable serial ports:")
    for i, port in enumerate(ports):
        print(f"  {i + 1}. {port.device} - {port.description}")

    if len(ports) == 0:
        print("  No serial ports found!")
        return None
    elif len(ports) == 1:
        print(f"\n  Auto-selecting: {ports[0].device}")
        return ports[0].device
    else:
        choice = input(f"\nSelect port (1-{len(ports)}): ").strip()
        try:
            return ports[int(choice) - 1].device
        except (ValueError, IndexError):
            return None


def connect_to_nodemcu(port):
    print(f"\nConnecting to {port}...")
    ser = serial.Serial(port, 115200, timeout=5)
    time.sleep(2)
    ser.flushInput()

    print("Waiting for NodeMCU...")
    start = time.time()
    while time.time() - start < 10:
        if ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line == "READY":
                print("NodeMCU is READY!\n")
                return ser
        time.sleep(0.1)

    print("NodeMCU connected (proceeding).\n")
    return ser


def do_scan(ser):
    """Request one WiFi scan. Returns dict of {bssid: rssi} and {bssid: ssid}."""
    ser.flushInput()
    ser.write(b"SCAN\n")

    results = {}
    ssid_map = {}
    start_time = time.time()

    while time.time() - start_time < 15:
        if ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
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


def collect_training_data(ser):
    """Collect many individual scans at each of 9 points."""
    all_samples = []  # list of {x, y, rssi: {bssid: value}}
    global_ssid_map = {}

    print("\n" + "=" * 50)
    print("  MLP TRAINING DATA COLLECTION")
    print("=" * 50)
    print(f"\n  9 points x {SCANS_PER_POINT} scans = {9 * SCANS_PER_POINT} samples")
    print(f"  Total time: ~15 minutes")
    print("\n  TIPS:")
    print("  - Hold NodeMCU at SAME HEIGHT every time")
    print("  - Stand still during each scan")
    print("  - Rotate a bit between scans for natural variation\n")

    # Test scan first
    print("Doing a test scan...")
    test_results, test_names = do_scan(ser)
    if not test_results:
        print("  WARNING: No Concordia WiFi found!")
        proceed = input("  Continue anyway? (y/n): ").strip().lower()
        if proceed != 'y':
            return None, None
    else:
        print(f"  Found {len(test_results)} Concordia APs - good!\n")

    for point_num, point_info in COLLECTION_POINTS.items():
        print(f"\n{'─' * 50}")
        print(f"  POINT {point_num}/9: {point_info['name']}")
        print(f"  Position: ({point_info['x']}, {point_info['y']}) mm")
        print(f"{'─' * 50}")

        input(f"\n  Walk to {point_info['name']} and press ENTER...")

        print(f"\n  Collecting {SCANS_PER_POINT} scans...\n")

        for scan_num in range(SCANS_PER_POINT):
            print(f"  Scan {scan_num + 1}/{SCANS_PER_POINT}...", end="", flush=True)
            results, names = do_scan(ser)
            global_ssid_map.update(names)

            if results:
                all_samples.append({
                    "x": point_info["x"],
                    "y": point_info["y"],
                    "point_id": point_num,
                    "rssi": results
                })
                print(f" {len(results)} APs")
            else:
                print(" (empty, skipping)")

            if scan_num < SCANS_PER_POINT - 1:
                time.sleep(0.8)

        print(f"\n  Point {point_num} done! Total samples so far: {len(all_samples)}")

    # Save everything
    training_data = {
        "room": {"width": ROOM_WIDTH, "height": ROOM_HEIGHT},
        "samples": all_samples,
        "ssid_map": global_ssid_map,
        "collection_points": COLLECTION_POINTS
    }

    with open(TRAINING_DATA_FILE, "w") as f:
        json.dump(training_data, f, indent=2)

    print(f"\n{'=' * 50}")
    print(f"  COLLECTION COMPLETE!")
    print(f"  Total samples: {len(all_samples)}")
    print(f"  Saved to: {TRAINING_DATA_FILE}")
    print(f"{'=' * 50}\n")

    return training_data


def main():
    print("\n" + "=" * 50)
    print("  MLP TRAINING DATA COLLECTOR")
    print(f"  Room: {ROOM_WIDTH}mm x {ROOM_HEIGHT}mm")
    print("=" * 50)

    port = find_nodemcu_port()
    if not port:
        return

    ser = connect_to_nodemcu(port)
    if not ser:
        return

    try:
        collect_training_data(ser)
    finally:
        ser.close()
        print("\nConnection closed.")


if __name__ == "__main__":
    main()