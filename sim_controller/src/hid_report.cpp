#include "hid_report.h"

#include <usb_hid.h>

const uint8_t CONTROLLER_REPORT_DESCRIPTOR[] = {
    0x05, 0x01,                    // Usage Page (Generic Desktop)
    0x09, 0x04,                    // Usage (Joystick)
    0xA1, 0x01,                    // Collection (Application)
    0x85, CONTROLLER_REPORT_ID,    //   Report ID
    //   8 buttons
    0x05, 0x09,                    //   Usage Page (Button)
    0x19, 0x01,                    //   Usage Minimum (1)
    0x29, 0x08,                    //   Usage Maximum (8)
    0x15, 0x00,                    //   Logical Minimum (0)
    0x25, 0x01,                    //   Logical Maximum (1)
    0x75, 0x01,                    //   Report Size (1)
    0x95, 0x08,                    //   Report Count (8)
    0x81, 0x02,                    //   Input (Data, Var, Abs)
    //   3 axes, 16 bit
    0x05, 0x01,                    //   Usage Page (Generic Desktop)
    0x09, 0x01,                    //   Usage (Pointer)
    0xA1, 0x00,                    //   Collection (Physical)
    0x09, 0x30,                    //     Usage (X)  steering
    0x09, 0x31,                    //     Usage (Y)  accelerator
    0x09, 0x32,                    //     Usage (Z)  brake
    0x15, 0x00,                    //     Logical Minimum (0)
    0x26, 0xFF, 0x7F,              //     Logical Maximum (32767)
    0x75, 0x10,                    //     Report Size (16)
    0x95, 0x03,                    //     Report Count (3)
    0x81, 0x02,                    //     Input (Data, Var, Abs)
    0xC0,                          //   End Collection
    0xC0,                          // End Collection
};
const uint16_t CONTROLLER_REPORT_DESCRIPTOR_SIZE = sizeof(CONTROLLER_REPORT_DESCRIPTOR);

bool ControllerHID::trySend() {
  if (!USBComposite.isReady() || usb_hid_get_pending() != 0) return false;
  sendReport();
  return true;
}
