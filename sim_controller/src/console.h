// Line-based command console on the USB CDC serial port, used for
// calibration and diagnostics. Type "help" in any serial terminal.
#pragma once

#include "inputs.h"

struct Inputs {
  Accelerator& accel;
  Brake& brake;
  Steering& steering;
};

void consoleBegin(Inputs& inputs);
void consolePoll(uint32_t nowMs);
