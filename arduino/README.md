# Arduino — WiFi Scanner

`wifi_scanner.ino` runs on a **NodeMCU ESP8266** and acts as the radio front-end
for the indoor positioning system.

## Behaviour

- Listens on serial at **115200 baud**.
- On receiving the command `SCAN\n`, calls `WiFi.scanNetworks()`.
- Filters to a whitelist of campus SSIDs (`Concordia Students`,
  `Concordia Staff`, `Concordia Guest`) and drops anything weaker than
  `-80 dBm`.
- Emits the result framed as:

  ```
  START:<count>
  AP:<ssid>|<bssid>|<rssi>|<channel>
  AP:...
  END
  ```

## Flashing

1. Open `wifi_scanner.ino` in the Arduino IDE.
2. Install the ESP8266 core (Boards Manager → "esp8266 by ESP8266 Community").
3. Select **NodeMCU 1.0 (ESP-12E Module)** and the correct serial port.
4. Upload.

## Customising

- `allowedSSIDs[]` — change the whitelist for a different building.
- `MIN_RSSI` — raise to be stricter about signal quality.
