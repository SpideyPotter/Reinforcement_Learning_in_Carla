// PRJ_IV sim controller firmware (Blue Pill / STM32F103C8)
//
//   Steering    AS5600 on I2C1 (SCL PB6, SDA PB7)  -> HID X
//   Accelerator potentiometer on PA0               -> HID Y
//   Brake       load cell via HX711 (DT PB12, SCK PB13) -> HID Z
//
// Enumerates as a composite USB device: a joystick plus a serial console for
// calibration (open the serial port at any baud rate and type "help").
//
// Boot notes: keep your foot off the brake while plugging in (auto tare), and
// have the wheel within +/-180 degrees of center (multi-turn tracking starts
// from the saved center).

#include <Arduino.h>
#include <USBComposite.h>
#include <libmaple/iwdg.h>

#include "config.h"
#include "console.h"
#include "hid_report.h"
#include "inputs.h"
#include "settings.h"
#include "motor.h"

USBHID HID;
USBCompositeSerial CompositeSerial;
ControllerHID controller(HID);

Accelerator accel;
Brake brake;
Steering steering;
Inputs inputs{accel, brake, steering};

static uint16_t toAxis(float x) { return static_cast<uint16_t>(x * AXIS_MAX + 0.5f); }

static void updateLed(uint32_t nowMs) {
  bool fault = steering.fault() || brake.fault();
  uint32_t period = fault ? 200 : 1000;          // fast blink = sensor fault
  bool on = (nowMs % period) < (fault ? 100 : 50);
  digitalWrite(PIN_LED, on ? LOW : HIGH);        // active LOW
}

void setup() {
  motorBegin();  // disable motor before sensor initialization and brake tare
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, LOW);

  settingsLoad();   // falls back to defaults on a blank or corrupt page

  accel.begin();
  brake.begin();
  steering.begin();
  brake.tare();     // foot off the pedal while plugging in

  USBComposite.setProductId(USB_PRODUCT_ID);
  USBComposite.setManufacturerString(USB_MANUFACTURER);
  USBComposite.setProductString(USB_PRODUCT);
  HID.setTXInterval(1);   // ask the host to poll every 1 ms
  HID.begin(CompositeSerial, CONTROLLER_REPORT_DESCRIPTOR, CONTROLLER_REPORT_DESCRIPTOR_SIZE);

  consoleBegin(inputs);

  iwdg_init(IWDG_PRE_256, WATCHDOG_RELOAD);   // resets the MCU if the loop ever hangs (e.g. I2C lockup)
}

void loop() {
  static uint32_t nextTickUs = micros();

  uint32_t nowUs = micros();
  if (static_cast<int32_t>(nowUs - nextTickUs) < 0) return;
  nextTickUs += LOOP_PERIOD_US;
  if (static_cast<int32_t>(nowUs - nextTickUs) > static_cast<int32_t>(LOOP_PERIOD_US)) {
    nextTickUs = nowUs + LOOP_PERIOD_US;   // fell behind (e.g. flash save): don't try to catch up
  }

  uint32_t nowMs = millis();
  iwdg_feed();

  accel.update();
  brake.update(nowMs);
  steering.update(nowMs);

  controller.report.steering = toAxis(steering.value());
  controller.report.throttle = toAxis(accel.value());
  controller.report.brake = toAxis(brake.value());
  controller.trySend();

  consolePoll(nowMs);
  motorUpdate(steering.wheelDeg(), !steering.fault() && !brake.fault(),
              USBComposite.isReady() && CompositeSerial.isConnected());
  updateLed(nowMs);
}
