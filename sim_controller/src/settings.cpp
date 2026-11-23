#include "settings.h"

#include <string.h>
#include <libmaple/flash.h>

#include "config.h"

// Last 1 KB page of the 128 KB flash. platformio.ini caps the program size
// at 127 KB so the firmware can never overlap it.
static const uint32_t SETTINGS_ADDR = 0x0801FC00;
static const uint32_t SETTINGS_MAGIC = 0x50524A34;  // "PRJ4"
static const uint16_t SETTINGS_VERSION = 1;

static_assert(sizeof(Settings) % 2 == 0, "flash is programmed in half-words");
static_assert(sizeof(Settings) <= 1024, "settings must fit in one flash page");

Settings settings;

static uint32_t crc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320 & -(crc & 1));
  }
  return ~crc;
}

static uint32_t settingsCrc(const Settings& s) {
  return crc32(reinterpret_cast<const uint8_t*>(&s), offsetof(Settings, crc));
}

void settingsDefaults() {
  memset(&settings, 0, sizeof(settings));
  settings.magic = SETTINGS_MAGIC;
  settings.version = SETTINGS_VERSION;
  settings.size = sizeof(Settings);
  settings.accelRest = DEFAULT_ACCEL_REST;
  settings.accelPress = DEFAULT_ACCEL_PRESS;
  settings.accelDeadzone = DEFAULT_ACCEL_DEADZONE;
  settings.brakeMax = DEFAULT_BRAKE_MAX;
  settings.brakeDeadzone = DEFAULT_BRAKE_DEADZONE;
  settings.brakeGamma = DEFAULT_BRAKE_GAMMA;
  settings.steerCenter = DEFAULT_STEER_CENTER;
  settings.steerInvert = DEFAULT_STEER_INVERT;
  settings.steerRangeDeg = DEFAULT_STEER_RANGE_DEG;
  settings.steerRatio = DEFAULT_STEER_RATIO;
}

bool settingsLoad() {
  Settings stored;
  memcpy(&stored, reinterpret_cast<const void*>(SETTINGS_ADDR), sizeof(stored));
  if (stored.magic != SETTINGS_MAGIC || stored.version != SETTINGS_VERSION ||
      stored.size != sizeof(Settings) || stored.crc != settingsCrc(stored)) {
    settingsDefaults();
    return false;
  }
  settings = stored;
  return true;
}

// ---------------- Raw flash programming ----------------
static bool flashWait() {
  uint32_t t0 = millis();
  while (FLASH_BASE->SR & FLASH_SR_BSY) {
    if (millis() - t0 > 100) return false;
  }
  bool ok = !(FLASH_BASE->SR & (FLASH_SR_PGERR | FLASH_SR_WRPRTERR));
  FLASH_BASE->SR = FLASH_SR_EOP | FLASH_SR_PGERR | FLASH_SR_WRPRTERR;  // write-1-to-clear
  return ok;
}

bool settingsSave() {
  settings.magic = SETTINGS_MAGIC;
  settings.version = SETTINGS_VERSION;
  settings.size = sizeof(Settings);
  settings.crc = settingsCrc(settings);

  FLASH_BASE->KEYR = 0x45670123;  // unlock sequence
  FLASH_BASE->KEYR = 0xCDEF89AB;

  bool ok = flashWait();
  if (ok) {  // erase page
    FLASH_BASE->CR |= FLASH_CR_PER;
    FLASH_BASE->AR = SETTINGS_ADDR;
    FLASH_BASE->CR |= FLASH_CR_STRT;
    ok = flashWait();
    FLASH_BASE->CR &= ~FLASH_CR_PER;
  }
  if (ok) {  // program half-words
    const uint16_t* src = reinterpret_cast<const uint16_t*>(&settings);
    volatile uint16_t* dst = reinterpret_cast<volatile uint16_t*>(SETTINGS_ADDR);
    FLASH_BASE->CR |= FLASH_CR_PG;
    for (size_t i = 0; ok && i < sizeof(Settings) / 2; i++) {
      dst[i] = src[i];
      ok = flashWait();
    }
    FLASH_BASE->CR &= ~FLASH_CR_PG;
  }
  FLASH_BASE->CR |= FLASH_CR_LOCK;

  return ok && memcmp(&settings, reinterpret_cast<const void*>(SETTINGS_ADDR), sizeof(settings)) == 0;
}
