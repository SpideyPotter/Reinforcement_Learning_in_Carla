// Custom HID joystick: 8 buttons (reserved for wheel buttons) and three
// 16-bit axes, X = steering, Y = accelerator, Z = brake, each 0..AXIS_MAX.
#pragma once

#include <USBComposite.h>

constexpr uint8_t CONTROLLER_REPORT_ID = 1;

struct __attribute__((packed)) ControllerReport {
  uint8_t reportId;
  uint8_t buttons;
  uint16_t steering;
  uint16_t throttle;
  uint16_t brake;
};

extern const uint8_t CONTROLLER_REPORT_DESCRIPTOR[];
extern const uint16_t CONTROLLER_REPORT_DESCRIPTOR_SIZE;

class ControllerHID : public HIDReporter {
 public:
  explicit ControllerHID(USBHID& hid)
      : HIDReporter(hid, reinterpret_cast<uint8_t*>(&report), sizeof(report), CONTROLLER_REPORT_ID) {
    report.reportId = CONTROLLER_REPORT_ID;
    report.buttons = 0;
    report.steering = 0;
    report.throttle = 0;
    report.brake = 0;
  }

  // Queues the report only if the previous one has gone out, so a host that
  // stops polling (sleep, unplugged) can never block the control loop.
  bool trySend();

  ControllerReport report;
};
