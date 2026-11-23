#include "as5600.h"

#include <SoftWire.h>

#include "config.h"

static constexpr uint8_t ADDRESS        = 0x36;
static constexpr uint8_t REG_STATUS     = 0x0B;
static constexpr uint8_t REG_RAW_ANGLE  = 0x0C;
static constexpr uint8_t REG_AGC        = 0x1A;  // followed by MAGNITUDE (2 bytes)
static constexpr uint8_t STATUS_MD      = 0x20;  // magnet detected
static constexpr uint8_t STATUS_ML      = 0x10;  // too weak
static constexpr uint8_t STATUS_MH      = 0x08;  // too strong

// Bit-banged I2C on the I2C1 pins (SCL PB6, SDA PB7). The STM32F103 hardware
// I2C locks up when its interrupt is delayed by USB (see the ST errata sheet), which
// made every transfer fail once USB was running. Software I2C has no such
// timing requirement; interrupts only stretch the clock, which I2C allows.
static SoftWire bus(PB6, PB7, SOFT_STANDARD);

void AS5600::begin() {
  bus.begin();
  bus.setClock(I2C_CLOCK_HZ);
}

bool AS5600::probe(uint8_t address) {
  bus.beginTransmission(address);
  return bus.endTransmission() == 0;
}

bool AS5600::readRegs(uint8_t reg, uint8_t* out, uint8_t n) {
  bus.beginTransmission(ADDRESS);
  bus.write(reg);
  if (bus.endTransmission() != 0) return false;
  if (bus.requestFrom(ADDRESS, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) out[i] = bus.read();
  return true;
}

bool AS5600::readRaw(uint16_t& raw) {
  uint8_t b[2];
  if (!readRegs(REG_RAW_ANGLE, b, 2)) return false;
  raw = (static_cast<uint16_t>(b[0] & 0x0F) << 8) | b[1];
  return true;
}

bool AS5600::readMagnet(Magnet& magnet) {
  uint8_t s;
  if (!readRegs(REG_STATUS, &s, 1)) return false;
  if (!(s & STATUS_MD)) magnet = MAGNET_MISSING;
  else if (s & STATUS_ML) magnet = MAGNET_WEAK;
  else if (s & STATUS_MH) magnet = MAGNET_STRONG;
  else magnet = MAGNET_OK;
  return true;
}

bool AS5600::readDiag(uint8_t& status, uint8_t& agc, uint16_t& magnitude) {
  uint8_t b[3];
  if (!readRegs(REG_STATUS, &status, 1) || !readRegs(REG_AGC, b, 3)) return false;
  agc = b[0];
  magnitude = (static_cast<uint16_t>(b[1] & 0x0F) << 8) | b[2];
  return true;
}

const char* AS5600::magnetName(Magnet m) {
  switch (m) {
    case MAGNET_MISSING: return "missing";
    case MAGNET_WEAK:    return "too-weak";
    case MAGNET_STRONG:  return "too-strong";
    default:             return "ok";
  }
}
