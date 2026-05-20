import serial
import serial.tools.list_ports
import time
import json
import os
import threading

# ============================================
# WALKING SURVEY - ONE PATH AT A TIME
# ============================================
# Run this script each time you want to add
# a path. Data accumulates in the same file.
#
# Usage:
#   1. Enter start and end coordinates
#   2. Press Enter to start walking
#   3. Press Enter when you arrive
#   4. Data is saved automatically
#   5. Add another path or quit
# ============================================

ROOM_WIDTH = 6870
ROOM_HEIGHT = 8220
DATABASE_FILE = "training_data.json"


def find_nodemcu_port():
    ports = serial.tools.list_ports.comports()
    print("\nAvailable serial ports:")
    for i, port in enumerate(ports):
        print(f"  {i + 1}. {port.device} - {port.description}")

    if len(ports) == 0:
        print("  No serial ports found!")
        return None
    elif len(ports) == 1:
        print(f"  Auto-selecting: {ports[0].device}")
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

    start = time.time()
    while time.time() - start < 10:
        if ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line == "READY":
                print("NodeMCU is READY!\n")
                return ser
        time.sleep(0.1)

    print("NodeMCU connected.\n")
    return ser


def read_scan(ser):
    """Read one scan result from serial."""
    results = {}
    ssid_map = {}
    start_time = time.time()

    while time.time() - start_time < 10:
        if ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith("AP:"):
                parts = line[3:].split("|")
                if len(parts) == 4:
                    results[parts[1]] = int(parts[2])
                    ssid_map[parts[1]] = parts[0]
            elif line == "END":
                return results, ssid_map
        time.sleep(0.02)

    return results, ssid_map


def load_database():
    """Load existing database or create empty one."""
    if os.path.exists(DATABASE_FILE):
        with open(DATABASE_FILE, "r") as f:
            data = json.load(f)
        print(f"  Loaded existing database: {len(data['samples'])} samples")
        return data
    else:
        print("  No existing database. Starting fresh.")
        return {
            "room": {"width": ROOM_WIDTH, "height": ROOM_HEIGHT},
            "samples": [],
            "ssid_map": {},
            "collection_method": "walking_survey"
        }


def save_database(database):
    """Save database to file."""
    with open(DATABASE_FILE, "w") as f:
        json.dump(database, f, indent=2)


def show_map(samples):
    """Show all collected points on a room map."""
    if not samples:
        print("\n  No data collected yet.")
        return

    grid_w = 30
    grid_h = 16
    grid = [[' ' for _ in range(grid_w)] for _ in range(grid_h)]

    for s in samples:
        gx = int((s["x"] / ROOM_WIDTH) * (grid_w - 1))
        gy = (grid_h - 1) - int((s["y"] / ROOM_HEIGHT) * (grid_h - 1))
        gx = max(0, min(grid_w - 1, gx))
        gy = max(0, min(grid_h - 1, gy))
        grid[gy][gx] = '·'

    print(f"\n  FRONT (y={ROOM_HEIGHT})")
    print(f"  ┌{'─' * grid_w}┐")
    for row in grid:
        print(f"  │{''.join(row)}│")
    print(f"  └{'─' * grid_w}┘")
    print(f"  ORIGIN (0,0)          BACK (y=0)")
    print(f"  · = data points ({len(samples)} total)\n")


def do_walk(ser, start_x, start_y, end_x, end_y):
    """Walk one path using repeated SCAN commands."""
    samples = []
    ssid_map = {}

    input("  Press ENTER when you're at the start point...")
    print("\n  >>> GO! Walk steadily to the end point. <<<")
    print("  >>> Press ENTER when you ARRIVE. <<<\n")

    walk_start_time = time.time()
    scans = []

    # Collect scans in a thread while waiting for Enter
    stop_flag = [False]

    def scan_loop():
        while not stop_flag[0]:
            ser.flushInput()
            ser.write(b"SCAN\n")
            results, names = read_scan(ser)
            if results:
                scans.append({
                    "timestamp": time.time(),
                    "rssi": results,
                    "names": names
                })
                print(f"  Scan {len(scans)} ({len(results)} APs)", flush=True)

    thread = threading.Thread(target=scan_loop, daemon=True)
    thread.start()

    # Wait for user to press Enter (arrived at end)
    input()
    stop_flag[0] = True
    walk_end_time = time.time()

    thread.join(timeout=5)

    # Flush leftover serial data
    time.sleep(0.3)
    ser.flushInput()

    total_time = walk_end_time - walk_start_time

    if not scans:
        print("  No scans captured! Try walking slower.")
        return [], {}

    print(f"\n  Walk done! {len(scans)} scans in {total_time:.1f} seconds")

    # Calculate positions based on timing
    for scan in scans:
        elapsed = scan["timestamp"] - walk_start_time
        progress = max(0.0, min(1.0, elapsed / total_time))

        x = round(start_x + (end_x - start_x) * progress)
        y = round(start_y + (end_y - start_y) * progress)

        samples.append({
            "x": x,
            "y": y,
            "rssi": scan["rssi"]
        })
        ssid_map.update(scan["names"])

    # Show positions
    print(f"\n  Positions captured:")
    for i, s in enumerate(samples):
        pct = round((i / max(1, len(samples) - 1)) * 100)
        print(f"    Scan {i+1}: ({s['x']}, {s['y']}) mm  [{pct}%]")

    return samples, ssid_map


def do_static(ser, x, y, num_scans=5):
    """Collect static scans at a single point."""
    samples = []
    ssid_map = {}

    print(f"  Collecting {num_scans} scans at ({x}, {y})...")

    for i in range(num_scans):
        print(f"    Scan {i+1}/{num_scans}...", end="", flush=True)
        ser.flushInput()
        ser.write(b"SCAN\n")
        results, names = read_scan(ser)
        if results:
            samples.append({"x": x, "y": y, "rssi": results})
            print(f" {len(results)} APs")
        else:
            print(" (empty)")
        ssid_map.update(names)
        time.sleep(0.5)

    return samples, ssid_map


def main():
    print("\n" + "=" * 50)
    print("  WALKING SURVEY COLLECTOR")
    print(f"  Room: {ROOM_WIDTH}mm x {ROOM_HEIGHT}mm")
    print("=" * 50)

    # Load existing data
    database = load_database()
    show_map(database["samples"])

    # Connect
    port = find_nodemcu_port()
    if not port:
        return

    ser = connect_to_nodemcu(port)
    if not ser:
        return

    try:
        while True:
            print("─" * 50)
            print("  Commands:")
            print("    walk    - Walk a path (enter start & end)")
            print("    static  - Stand at a point (enter x,y)")
            print("    map     - Show current data coverage")
            print("    undo    - Remove last path/scan")
            print("    quit    - Save and exit")
            print()

            cmd = input("  >> ").strip().lower()

            if cmd == "quit" or cmd == "q":
                break

            elif cmd == "map" or cmd == "m":
                show_map(database["samples"])

            elif cmd == "undo" or cmd == "u":
                if database["samples"]:
                    # Count how many samples were in the last batch
                    # (rough: remove last 10 or until position changes significantly)
                    removed = 0
                    if len(database["samples"]) > 0:
                        last = database["samples"][-1]
                        while (database["samples"] and
                               abs(database["samples"][-1]["x"] - last["x"]) < 500 and
                               abs(database["samples"][-1]["y"] - last["y"]) < 500):
                            database["samples"].pop()
                            removed += 1
                            if not database["samples"]:
                                break
                    print(f"  Removed {removed} samples")
                    save_database(database)
                    show_map(database["samples"])
                else:
                    print("  Nothing to undo!")

            elif cmd == "walk" or cmd == "w":
                print("\n  Enter START point:")
                start_input = input("    x,y: ").strip()
                print("  Enter END point:")
                end_input = input("    x,y: ").strip()

                try:
                    sx, sy = map(int, start_input.split(','))
                    ex, ey = map(int, end_input.split(','))

                    print(f"\n  Path: ({sx},{sy}) → ({ex},{ey})")

                    new_samples, new_ssids = do_walk(ser, sx, sy, ex, ey)

                    if new_samples:
                        database["samples"].extend(new_samples)
                        database["ssid_map"].update(new_ssids)
                        save_database(database)
                        print(f"\n  Saved! Total samples: {len(database['samples'])}")
                        show_map(database["samples"])

                except ValueError:
                    print("  Invalid format! Use: x,y (example: 0,0)")

            elif cmd == "static" or cmd == "s":
                coords = input("  Point x,y: ").strip()
                try:
                    px, py = map(int, coords.split(','))
                    input(f"  Stand at ({px},{py}). Press ENTER when ready...")

                    new_samples, new_ssids = do_static(ser, px, py)

                    if new_samples:
                        database["samples"].extend(new_samples)
                        database["ssid_map"].update(new_ssids)
                        save_database(database)
                        print(f"\n  Saved! Total samples: {len(database['samples'])}")

                except ValueError:
                    print("  Invalid format! Use: x,y")

            else:
                print("  Unknown command. Try: walk, static, map, undo, quit")

    finally:
        ser.close()
        save_database(database)
        print(f"\n  Database saved: {len(database['samples'])} total samples")
        print("  Connection closed. Goodbye!")


if __name__ == "__main__":
    main()