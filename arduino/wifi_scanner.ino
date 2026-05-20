#include <ESP8266WiFi.h>

// ============================================
// WIFI RSSI SCANNER - FILTERED
// ============================================
// Only sends Concordia WiFi networks to Python.
// Ignores random hotspots and weak signals.
// ============================================

// === WHITELIST: Your school's WiFi names ===
const int NUM_ALLOWED = 3;
String allowedSSIDs[NUM_ALLOWED] = {
  "Concordia Students",
  "Concordia Staff",
  "Concordia Guest"
};

// Ignore signals weaker than this (too noisy)
const int MIN_RSSI = -80;

bool isAllowed(String ssid) {
  for (int i = 0; i < NUM_ALLOWED; i++) {
    if (ssid.equalsIgnoreCase(allowedSSIDs[i])) return true;
  }
  return false;
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(1000);
  Serial.println("READY");
}

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "SCAN") {
      int n = WiFi.scanNetworks(false, true, 0);

      // Count how many pass the filter
      int passCount = 0;
      for (int i = 0; i < n; i++) {
        String ssid = WiFi.SSID(i);
        int rssi = WiFi.RSSI(i);
        if (isAllowed(ssid) && rssi >= MIN_RSSI) {
          passCount++;
        }
      }

      Serial.print("START:");
      Serial.println(passCount);

      // Send only filtered results
      for (int i = 0; i < n; i++) {
        String ssid = WiFi.SSID(i);
        int rssi = WiFi.RSSI(i);

        if (isAllowed(ssid) && rssi >= MIN_RSSI) {
          Serial.print("AP:");
          Serial.print(ssid);
          Serial.print("|");
          Serial.print(WiFi.BSSIDstr(i));
          Serial.print("|");
          Serial.print(rssi);
          Serial.print("|");
          Serial.println(WiFi.channel(i));
        }
      }

      Serial.println("END");
    }
  }
}