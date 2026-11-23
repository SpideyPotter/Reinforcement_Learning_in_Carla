// Compile-time configuration: pins, timing and factory-default calibration.
// Runtime calibration lives in Settings (src/settings.h) and is editable over
// the USB serial console without reflashing.
#pragma once

#include <Arduino.h>

// ---------------- Pins ----------------
// Accelerator potentiometer: wiper -> PA0, ends -> 3.3V / GND.
constexpr uint8_t PIN_ACCEL_POT = PA0;
// HX711 load-cell amplifier (brake), powered from 3.3V.
constexpr uint8_t PIN_HX711_DT  = PB12;
constexpr uint8_t PIN_HX711_SCK = PB13;
// AS5600 steering sensor on hardware I2C1: SCL = PB6, SDA = PB7 (fixed by Wire).
// Status LED on the Blue Pill (active LOW).
constexpr uint8_t PIN_LED = PC13;

// ---------------- USB identity ----------------
constexpr uint16_t USB_PRODUCT_ID = 0x0032;   // new ID so the OS doesn't reuse an old cached descriptor
#define USB_MANUFACTURER "PRJ_IV"
#define USB_PRODUCT      "PRJ_IV Sim Controller"

// ---------------- Timing ----------------
constexpr uint32_t LOOP_PERIOD_US       = 1000;  // 1 kHz control loop / HID report rate
constexpr uint32_t AS5600_STATUS_MS     = 100;   // how often to re-check the magnet status
constexpr uint32_t HX711_TIMEOUT_MS     = 500;   // no sample for this long -> brake fault
constexpr uint32_t STREAM_PERIOD_MS     = 50;    // console "stream on" print rate
constexpr uint32_t I2C_CLOCK_HZ         = 100000; // AS5600 software I2C; 100 kHz, or 400000 for fast mode
constexpr uint32_t AS5600_RETRY_MS      = 100;   // while the sensor is failing, retry this often
constexpr uint16_t WATCHDOG_RELOAD      = 625;   // 40 kHz / 256 / 625 ~= 4 s timeout

// ---------------- HID axis range ----------------
constexpr uint16_t AXIS_MAX = 32767;   // 15-bit positive range, avoids signed-logical-max quirks

// ---------------- Factory defaults ----------------
// Accelerator (12-bit ADC counts, ratiometric). Values from the old bluepill_pedals sketch.
constexpr float DEFAULT_ACCEL_REST     = 3280.0f;
constexpr float DEFAULT_ACCEL_PRESS    = 2400.0f;
constexpr float DEFAULT_ACCEL_DEADZONE = 0.02f;   // fraction at each end
// Brake (raw HX711 delta after tare). Sign is taken from the value, so a load cell
// that reads negative when pressed just needs a negative brake_max.
constexpr float DEFAULT_BRAKE_MAX      = 200000.0f;
constexpr float DEFAULT_BRAKE_DEADZONE = 0.02f;
constexpr float DEFAULT_BRAKE_GAMMA    = 1.0f;    // >1 = softer start, <1 = more initial bite
// Steering.
constexpr uint16_t DEFAULT_STEER_CENTER = 2048;   // AS5600 raw count at wheel center
constexpr float DEFAULT_STEER_RANGE_DEG = 900.0f; // lock-to-lock wheel rotation
constexpr float DEFAULT_STEER_RATIO     = 1.0f;   // sensor turns per wheel turn
constexpr bool  DEFAULT_STEER_INVERT    = false;
