// Persistent calibration, stored in the last 1 KB page of flash.
#pragma once

#include <Arduino.h>

struct Settings {
  uint32_t magic;
  uint16_t version;
  uint16_t size;

  float accelRest;        // ADC counts, pedal released
  float accelPress;       // ADC counts, pedal fully pressed
  float accelDeadzone;    // fraction 0..0.4 at each end

  float brakeMax;         // signed raw delta at full brake
  float brakeDeadzone;
  float brakeGamma;

  uint16_t steerCenter;   // AS5600 raw count at center
  uint8_t  steerInvert;   // 0 / 1
  uint8_t  reserved0;
  float steerRangeDeg;    // lock-to-lock
  float steerRatio;       // sensor turns per wheel turn

  uint32_t crc;           // CRC32 of everything above
};

extern Settings settings;

void settingsDefaults();
bool settingsLoad();      // false (and defaults applied) if flash is blank/corrupt
bool settingsSave();
