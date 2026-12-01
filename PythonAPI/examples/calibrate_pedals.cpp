// Blue Pill CALIBRATION TOOL (separate from the pedal firmware).
// Same wiring as the pedals: pot on PA0, HX711 DT=PB12, SCK=PB13, all at 3.3V.
// Talks over USB serial. Open with:  pio device monitor -p <your usbmodem port>
//
// Keys:  t = tare (foot OFF)    r = reset peaks      1 = save accel RESTING value
//        2 = save accel PRESSED value   k = calibrate with a known weight (kg)
//        p = print the constants to paste   x = pause/resume stream   h = help

#include <Arduino.h>
#include <USBComposite.h>

const int POT_PIN = PA0;
const int HX_DT   = PB12;
const int HX_SCK  = PB13;

USBCompositeSerial CompositeSerial;

long  offset = 0;
float accelSmooth = 0, brakeSmooth = 0;
float brakeMax = 0, brakeMin = 0;
float accelRest = 0, accelPress = 0;
bool  haveRest = false, havePress = false;
float countsPerKg = 0;
bool  paused = false, awaitingWeight = false;
char  wbuf[16]; int wlen = 0;
uint32_t lastPrint = 0;

bool hxReady() { return digitalRead(HX_DT) == LOW; }

long hxRead() {
  long v = 0;
  noInterrupts();
  for (int i = 0; i < 24; i++) {
    digitalWrite(HX_SCK, HIGH); delayMicroseconds(1);
    v = (v << 1) | digitalRead(HX_DT);
    digitalWrite(HX_SCK, LOW);  delayMicroseconds(1);
  }
  digitalWrite(HX_SCK, HIGH); delayMicroseconds(1);
  digitalWrite(HX_SCK, LOW);
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;
  return v;
}

void tare() {
  long sum = 0; int n = 0; uint32_t t0 = millis();
  while (n < 10 && millis() - t0 < 2000) if (hxReady()) { sum += hxRead(); n++; }
  offset = n ? sum / n : 0;
  brakeSmooth = brakeMax = brakeMin = 0;
  CompositeSerial.println("Tared. Brake zero set.");
}

void help() {
  CompositeSerial.println("\n--- Calibration keys ---");
  CompositeSerial.println("t tare (foot OFF) | r reset peaks | 1 accel REST | 2 accel PRESSED");
  CompositeSerial.println("k known-weight calibration | p print constants | x pause | h help\n");
}

void printConstants() {
  float peak = max(fabs(brakeMax), fabs(brakeMin));
  int sign = (fabs(brakeMax) >= fabs(brakeMin)) ? 1 : -1;
  CompositeSerial.println("\n===== PASTE INTO bluepill_pedals/src/main.cpp =====");
  CompositeSerial.print("const float ACCEL_REST  = ");
  if (haveRest) CompositeSerial.print(accelRest, 0); else CompositeSerial.print("/* press 1 first */ 3280");
  CompositeSerial.println(";");
  CompositeSerial.print("const float ACCEL_PRESS = ");
  if (havePress) CompositeSerial.print(accelPress, 0); else CompositeSerial.print("/* press 2 first */ 2400");
  CompositeSerial.println(";");
  CompositeSerial.print("const float BRAKE_MAX  = "); CompositeSerial.print(peak * 0.9f, 0);
  CompositeSerial.println(";   // 90% of your hardest press");
  CompositeSerial.print("const int   BRAKE_SIGN = "); CompositeSerial.print(sign);
  CompositeSerial.println(";");
  if (countsPerKg > 0) {
    CompositeSerial.print("// counts per kg = "); CompositeSerial.print(countsPerKg, 1);
    CompositeSerial.print("  -> BRAKE_MAX corresponds to ");
    CompositeSerial.print(peak * 0.9f / countsPerKg, 1); CompositeSerial.println(" kg");
  }
  CompositeSerial.println("====================================================\n");
}

void handleKey(char c) {
  if (awaitingWeight) {
    if (c == '\n' || c == '\r') {
      if (wlen > 0) {
        wbuf[wlen] = 0;
        float kg = atof(wbuf);
        if (kg > 0) {
          countsPerKg = fabs(brakeSmooth) / kg;
          CompositeSerial.print("Counts at load: "); CompositeSerial.print(brakeSmooth, 0);
          CompositeSerial.print("  -> counts per kg = "); CompositeSerial.println(countsPerKg, 1);
        }
      }
      awaitingWeight = false; paused = false; wlen = 0;
    } else if (wlen < 15 && ((c >= '0' && c <= '9') || c == '.')) {
      wbuf[wlen++] = c;
    }
    return;
  }
  switch (c) {
    case 't': tare(); break;
    case 'r': brakeMax = brakeMin = brakeSmooth; CompositeSerial.println("Peaks reset."); break;
    case '1': accelRest = accelSmooth; haveRest = true;
              CompositeSerial.print("Accel REST saved: "); CompositeSerial.println(accelRest, 0); break;
    case '2': accelPress = accelSmooth; havePress = true;
              CompositeSerial.print("Accel PRESSED saved: "); CompositeSerial.println(accelPress, 0); break;
    case 'k': awaitingWeight = true; paused = true; wlen = 0;
              CompositeSerial.println("Hold the known weight steady on the pedal, type its weight in kg, press Enter:"); break;
    case 'p': printConstants(); break;
    case 'x': paused = !paused; break;
    case 'h': help(); break;
  }
}

void setup() {
  pinMode(POT_PIN, INPUT_ANALOG);
  pinMode(HX_DT, INPUT);
  pinMode(HX_SCK, OUTPUT);
  digitalWrite(HX_SCK, LOW);
  CompositeSerial.registerComponent();
  USBComposite.begin();
  while (!USBComposite);
  accelSmooth = analogRead(POT_PIN);
  delay(1500);
  tare();
  help();
}

void loop() {
  uint32_t s = 0;
  for (int i = 0; i < 8; i++) s += analogRead(POT_PIN);
  accelSmooth = accelSmooth * 0.8f + (s / 8.0f) * 0.2f;

  if (hxReady()) {
    brakeSmooth = brakeSmooth * 0.7f + (hxRead() - offset) * 0.3f;
    if (brakeSmooth > brakeMax) brakeMax = brakeSmooth;
    if (brakeSmooth < brakeMin) brakeMin = brakeSmooth;
  }

  while (CompositeSerial.available()) handleKey((char)CompositeSerial.read());

  if (!paused && millis() - lastPrint >= 200) {
    lastPrint = millis();
    CompositeSerial.print("accel_raw="); CompositeSerial.print(accelSmooth, 0);
    CompositeSerial.print("   brake_delta="); CompositeSerial.print(brakeSmooth, 0);
    CompositeSerial.print("   peak+="); CompositeSerial.print(brakeMax, 0);
    CompositeSerial.print("   peak-="); CompositeSerial.println(brakeMin, 0);
  }
}
