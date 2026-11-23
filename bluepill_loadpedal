// Blue Pill (STM32F103C8) USB HID pedals
//   Accelerator pot  -> PA0 (ADC), pot powered from 3.3V
//   Load cell HX711  -> DT = PB12, SCK = PB13, HX711 VCC = 3.3V
//   USB              -> PA11 / PA12 (built-in USB port, nothing to wire)
// Shows up as a USB joystick: X = accelerator, Y = brake (0..1023).

#include <Arduino.h>
#include <USBComposite.h>

// ---------------- Pins ----------------
const int POT_PIN = PA0;
const int HX_DT   = PB12;
const int HX_SCK  = PB13;

// ---------------- Accelerator calibration (12-bit ADC, 0..4095) ----------------
// Ratiometric, so your Uno readings carry over: 820/1023*4095 ~ 3283, 600/1023*4095 ~ 2402.
// Re-measure on the Blue Pill and adjust.
const float ACCEL_REST  = 3280;   // pedal released
const float ACCEL_PRESS = 2400;   // pedal fully pressed
const float DEADZONE    = 0.02;   // 2% at each end

// ---------------- Brake calibration ----------------
const float BRAKE_MAX  = 200000;  // raw delta at full brake force: set from your readings
const int   BRAKE_SIGN = 1;       // set to -1 if the value goes down when you press

USBHID HID;
HIDJoystick Joystick(HID);

float accelSmooth = 0;
float brakeSmooth = 0;
long  brakeOffset = 0;

// ---------------- HX711 (bit-banged, no library) ----------------
bool hxReady() { return digitalRead(HX_DT) == LOW; }

long hxRead() {
  long v = 0;
  noInterrupts();                       // keep the clock pulses short and uninterrupted
  for (int i = 0; i < 24; i++) {
    digitalWrite(HX_SCK, HIGH);
    delayMicroseconds(1);
    v = (v << 1) | digitalRead(HX_DT);
    digitalWrite(HX_SCK, LOW);
    delayMicroseconds(1);
  }
  digitalWrite(HX_SCK, HIGH);           // 25th pulse: next conversion = channel A, gain 128
  delayMicroseconds(1);
  digitalWrite(HX_SCK, LOW);
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;    // sign-extend 24-bit value
  return v;
}

float clamp01(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

float applyDeadzone(float x) {          // 0..1 in, 0..1 out
  x = (x - DEADZONE) / (1.0f - 2 * DEADZONE);
  return clamp01(x);
}

void setup() {
  pinMode(POT_PIN, INPUT_ANALOG);
  pinMode(HX_DT, INPUT);
  pinMode(HX_SCK, OUTPUT);
  digitalWrite(HX_SCK, LOW);

  HID.begin(HID_JOYSTICK);
  while (!USBComposite);
  Joystick.setManualReportMode(true);   // we send one combined report per loop

  accelSmooth = analogRead(POT_PIN);

  // Tare the brake: keep your foot OFF the pedal when plugging in
  long sum = 0; int n = 0;
  uint32_t t0 = millis();
  while (n < 10 && millis() - t0 < 2000) {
    if (hxReady()) { sum += hxRead(); n++; }
  }
  brakeOffset = n ? sum / n : 0;
}

void loop() {
  // ----- Accelerator: oversample 8x, smooth, normalise, invert -----
  uint32_t s = 0;
  for (int i = 0; i < 8; i++) s += analogRead(POT_PIN);
  float raw = s / 8.0f;
  accelSmooth = accelSmooth * 0.8f + raw * 0.2f;
  float accel = applyDeadzone(clamp01((ACCEL_REST - accelSmooth) / (ACCEL_REST - ACCEL_PRESS)));

  // ----- Brake: only update when HX711 has a new sample -----
  if (hxReady()) {
    long b = (hxRead() - brakeOffset) * BRAKE_SIGN;
    brakeSmooth = brakeSmooth * 0.7f + b * 0.3f;
  }
  float brake = applyDeadzone(clamp01(brakeSmooth / BRAKE_MAX));

  // ----- Send as USB joystick axes (10-bit: 0..1023) -----
  Joystick.X((uint16_t)(accel * 1023));
  Joystick.Y((uint16_t)(brake * 1023));
  Joystick.send();

  delay(2);   // ~500 Hz report rate
}
