// Input channels: each one reads its sensor, filters it and produces a
// normalised 0..1 value using the current Settings.
#pragma once

#include <Arduino.h>

#include "as5600.h"
#include "hx711.h"

class Accelerator {
 public:
  void begin();
  void update();
  float raw() const { return smooth_; }   // filtered ADC counts
  float value() const;                    // 0 = released, 1 = floored

 private:
  float smooth_ = 0;
};

class Brake {
 public:
  Brake();
  void begin();
  void update(uint32_t nowMs);
  bool tare(uint8_t samples = 10, uint32_t timeoutMs = 2000);
  float raw() const { return smooth_; }   // filtered delta from tare
  int32_t offset() const { return offset_; }
  bool fault() const { return fault_; }
  float value() const;                    // 0 = released, 1 = full force

 private:
  HX711 hx_;
  int32_t offset_ = 0;
  float smooth_ = 0;
  uint32_t lastSampleMs_ = 0;
  bool fault_ = true;
};

class Steering {
 public:
  void begin();
  void update(uint32_t nowMs);
  void recenter();                        // current position becomes center
  float wheelDeg() const;                 // signed, 0 = center
  float value() const;                    // 0 = full left, 0.5 = center, 1 = full right
  uint16_t raw() const { return lastRaw_; }
  bool fault() const { return fault_; }
  AS5600::Magnet magnet() const { return magnet_; }
  uint32_t errorCount() const { return errors_; }
  AS5600& sensor() { return sensor_; }

 private:
  AS5600 sensor_;
  bool tracking_ = false;                 // multi-turn position valid
  uint16_t lastRaw_ = 0;
  int32_t position_ = 0;                  // sensor counts from center, unwrapped
  uint8_t consecutiveErrors_ = 0;
  uint32_t errors_ = 0;
  uint32_t lastStatusMs_ = 0;
  uint32_t lastRetryMs_ = 0;
  AS5600::Magnet magnet_ = AS5600::MAGNET_MISSING;
  bool fault_ = true;
};
