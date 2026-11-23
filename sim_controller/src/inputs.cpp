#include "inputs.h"

#include <math.h>

#include "config.h"
#include "settings.h"

static float clamp01(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

// Maps 0..1 to 0..1 with a dead band of `dz` at each end.
static float deadzone(float x, float dz) {
  if (dz <= 0) return clamp01(x);
  if (dz >= 0.45f) dz = 0.45f;
  return clamp01((x - dz) / (1.0f - 2 * dz));
}

// Wraps a sensor-count difference into -2048..2047.
static int32_t wrapCounts(int32_t d) {
  d %= AS5600::COUNTS;
  if (d >= AS5600::COUNTS / 2) d -= AS5600::COUNTS;
  if (d < -AS5600::COUNTS / 2) d += AS5600::COUNTS;
  return d;
}

// ---------------- Accelerator ----------------
static float readPot() {
  uint32_t s = 0;
  for (int i = 0; i < 16; i++) s += analogRead(PIN_ACCEL_POT);
  return s / 16.0f;
}

void Accelerator::begin() {
  pinMode(PIN_ACCEL_POT, INPUT_ANALOG);
  smooth_ = readPot();
}

void Accelerator::update() { smooth_ += 0.2f * (readPot() - smooth_); }

float Accelerator::value() const {
  float span = settings.accelPress - settings.accelRest;   // sign handles either pot direction
  if (fabsf(span) < 1.0f) return 0;
  return deadzone((smooth_ - settings.accelRest) / span, settings.accelDeadzone);
}

// ---------------- Brake ----------------
Brake::Brake() : hx_(PIN_HX711_DT, PIN_HX711_SCK) {}

void Brake::begin() { hx_.begin(); }

bool Brake::tare(uint8_t samples, uint32_t timeoutMs) {
  int32_t sum = 0;   // <=255 x 24-bit samples fits in 32 bits
  uint8_t n = 0;
  uint32_t t0 = millis();
  while (n < samples && millis() - t0 < timeoutMs) {
    if (hx_.ready()) { sum += hx_.read(); n++; }
  }
  if (n == 0) return false;
  offset_ = sum / n;
  smooth_ = 0;
  lastSampleMs_ = millis();
  fault_ = false;
  return true;
}

void Brake::update(uint32_t nowMs) {
  if (hx_.ready()) {
    float delta = static_cast<float>(hx_.read() - offset_);
    smooth_ += 0.5f * (delta - smooth_);
    lastSampleMs_ = nowMs;
    fault_ = false;
  } else if (nowMs - lastSampleMs_ > HX711_TIMEOUT_MS) {
    fault_ = true;
  }
}

float Brake::value() const {
  if (fault_ || fabsf(settings.brakeMax) < 1.0f) return 0;
  float x = deadzone(smooth_ / settings.brakeMax, settings.brakeDeadzone);
  if (settings.brakeGamma > 0 && settings.brakeGamma != 1.0f) x = powf(x, settings.brakeGamma);
  return x;
}

// ---------------- Steering ----------------
void Steering::begin() { sensor_.begin(); }

void Steering::update(uint32_t nowMs) {
  // A missing sensor makes every I2C transfer time out; while it is failing,
  // only retry every AS5600_RETRY_MS so the pedals keep their 1 kHz loop.
  if (consecutiveErrors_ >= 10) {
    if (nowMs - lastRetryMs_ < AS5600_RETRY_MS) return;
    lastRetryMs_ = nowMs;
  }

  uint16_t raw;
  if (sensor_.readRaw(raw)) {
    consecutiveErrors_ = 0;
    if (!tracking_) {
      // Fresh start: assume the wheel is within +/-180 sensor degrees of center.
      position_ = wrapCounts(static_cast<int32_t>(raw) - settings.steerCenter);
      tracking_ = true;
    } else {
      position_ += wrapCounts(static_cast<int32_t>(raw) - lastRaw_);
    }
    lastRaw_ = raw;
  } else {
    errors_++;
    if (consecutiveErrors_ < 255) consecutiveErrors_++;
    // Lost too many samples: turns may have been missed, so restart tracking.
    if (consecutiveErrors_ >= 10) tracking_ = false;
  }

  if (consecutiveErrors_ == 0 && nowMs - lastStatusMs_ >= AS5600_STATUS_MS) {
    lastStatusMs_ = nowMs;
    AS5600::Magnet m;
    if (sensor_.readMagnet(m)) magnet_ = m;
    else { magnet_ = AS5600::MAGNET_MISSING; errors_++; }
  }

  fault_ = !tracking_ || consecutiveErrors_ != 0 || magnet_ != AS5600::MAGNET_OK;
}

void Steering::recenter() {
  settings.steerCenter = lastRaw_;
  position_ = 0;
}

float Steering::wheelDeg() const {
  float ratio = settings.steerRatio > 0.01f ? settings.steerRatio : 1.0f;
  float deg = position_ * (360.0f / AS5600::COUNTS) / ratio;
  return settings.steerInvert ? -deg : deg;
}

float Steering::value() const {
  if (fault_ || settings.steerRangeDeg < 1.0f) return 0.5f;
  return clamp01(0.5f + wheelDeg() / settings.steerRangeDeg);
}
