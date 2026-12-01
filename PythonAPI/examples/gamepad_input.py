"""SDL-mapped PS4 input. Run this file to check controls without CARLA."""
import argparse
import os
import time

# This Windows DS4 v2 GUID is absent from pygame 2.6.1's bundled SDL database.
# Axis/button layout follows SDL's PS4 Controller mapping (Sony 054c:09cc).
# Scope the fallback to this exact device; preserve user-provided mappings.
_DS4_GUID = "03008fe54c050000cc09000000007700"
_DS4_MAPPING = (
    _DS4_GUID + ",PS4 Controller,a:b1,b:b2,x:b0,y:b3,back:b8,start:b9,"
    "guide:b12,leftshoulder:b4,rightshoulder:b5,leftstick:b10,rightstick:b11,"
    "leftx:a0,lefty:a1,rightx:a2,righty:a5,lefttrigger:a3,righttrigger:a4,"
    "dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,"
)
if _DS4_GUID not in os.environ.get("SDL_GAMECONTROLLERCONFIG", ""):
    os.environ["SDL_GAMECONTROLLERCONFIG"] = (
        os.environ.get("SDL_GAMECONTROLLERCONFIG", "") + "\n" + _DS4_MAPPING
    ).strip()

import pygame
from pygame._sdl2 import controller


def stick(value, deadzone=0.08):
    value = max(-1.0, min(1.0, value / 32767.0))
    magnitude = max(0.0, (abs(value) - deadzone) / (1.0 - deadzone))
    return magnitude if value >= 0 else -magnitude


def trigger(value, deadzone=0.03):
    value = max(0.0, min(1.0, value / 32767.0))
    return max(0.0, (value - deadzone) / (1.0 - deadzone))


class GamepadInput:
    def __init__(self, index=None):
        controller.init()
        available = [i for i in range(controller.get_count()) if controller.is_controller(i)]
        if index is None:
            if len(available) != 1:
                raise RuntimeError("Expected one SDL controller; found %s. Connect the PS4 pad or select --controller-index." % available)
            index = available[0]
        if index not in available:
            raise RuntimeError("No SDL-mapped controller at index %s" % index)
        self.device = controller.Controller(index)
        self.name = "gamepad %s" % self.device.name

    def handle_event(self, event):
        pass  # attached() is checked on every read; reconnect requires restart.

    def read(self):
        try:
            if not self.device.attached():
                return False, 0.0, 0.0, None
            steer = stick(self.device.get_axis(pygame.CONTROLLER_AXIS_LEFTX))
            gas = trigger(self.device.get_axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT))
            brake = trigger(self.device.get_axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT))
            return True, gas * 100.0, brake * 100.0, steer
        except pygame.error:
            return False, 0.0, 0.0, None

    def status(self):
        return self.name if self.device.attached() else "CONTROLLER DISCONNECTED - restart collection"

    def close(self):
        self.device.quit()


class GamepadSteering:
    name = "gamepad left stick"

    def read(self, keys, dt, sampled_steer):
        value = sampled_steer if sampled_steer is not None else 0.0
        return value, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller-index", type=int)
    args = parser.parse_args()
    pygame.init()
    pygame.display.set_mode((600, 120))
    pygame.display.set_caption("PS4 check - left stick / R2 gas / L2 brake; close to exit")
    pad = None
    try:
        pad = GamepadInput(args.controller_index)
        print(pad.name, flush=True)
        while not any(event.type == pygame.QUIT for event in pygame.event.get()):
            valid, gas, brake, steer = pad.read()
            print("valid=%s gas=%5.1f brake=%5.1f steer=%s" % (valid, gas, brake, steer), flush=True)
            time.sleep(0.1)
    finally:
        if pad is not None:
            pad.close()
        pygame.quit()
