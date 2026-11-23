// Minimal non-blocking HX711 driver (channel A, gain 128), bit-banged.
#pragma once

#include <Arduino.h>

class HX711 {
 public:
  HX711(uint8_t dtPin, uint8_t sckPin) : dt_(dtPin), sck_(sckPin) {}
  void begin();
  bool ready() const { return digitalRead(dt_) == LOW; }
  int32_t read();   // call only when ready(); takes ~60 us with interrupts off

 private:
  uint8_t dt_, sck_;
};
