// AS5600 12-bit magnetic angle sensor over I2C.
#pragma once

#include <Arduino.h>

class AS5600 {
 public:
  static constexpr uint16_t COUNTS = 4096;

  enum Magnet : uint8_t { MAGNET_MISSING, MAGNET_WEAK, MAGNET_STRONG, MAGNET_OK };

  void begin();
  bool readRaw(uint16_t& raw);        // RAW ANGLE register, 0..4095
  bool readMagnet(Magnet& magnet);    // STATUS register
  // Raw diagnostics: STATUS bits, AGC (0..255 at 5V, 0..128 at 3.3V) and CORDIC magnitude.
  bool readDiag(uint8_t& status, uint8_t& agc, uint16_t& magnitude);

  static const char* magnetName(Magnet m);
  static bool probe(uint8_t address);   // true if a device ACKs (bus scan)

 private:
  static bool readRegs(uint8_t reg, uint8_t* out, uint8_t n);
};
