#include "motor.h"
#include <HardwareTimer.h>
#include <math.h>

namespace {
constexpr uint8_t PWM_PIN = PA7, DIR_PIN = PB0;
constexpr float MAX_PWM = 75, TRAVEL_LIMIT = 450;
volatile bool armed = false, timedOut = false;
volatile uint16_t commandTicks = 0, loopTicks = 0;
float demand = 0, output = 0, angleNow = 0;
bool ready = false;
const char* fault = "boot";
void outputOff() {
  pinMode(PWM_PIN, OUTPUT);
  digitalWrite(PWM_PIN, LOW);
}
// Interrupt deadline does not depend on serial or sensor processing.
void cutoffTick() {
  if (!armed) return;
  if (commandTicks) --commandTicks;
  if (loopTicks) --loopTicks;
  if (!commandTicks || !loopTicks) {
    armed = false;
    timedOut = true;
    outputOff();
  }
}
void trip(const char* reason) { motorStop(); fault = reason; }
}

void motorBegin() {
  outputOff();
  digitalWrite(DIR_PIN, LOW);
  pinMode(DIR_PIN, OUTPUT);
  Timer3.pause();
  Timer3.setPeriod(50); // 20 kHz
  Timer3.setCompare(TIMER_CH2, 0);
  Timer3.refresh();
  Timer3.resume();
  Timer2.pause();
  Timer2.setPeriod(1000);
  Timer2.setMode(TIMER_CH1, TIMER_OUTPUT_COMPARE);
  Timer2.setCompare(TIMER_CH1, Timer2.getOverflow());
  Timer2.attachInterrupt(TIMER_CH1, cutoffTick);
  Timer2.refresh();
  Timer2.resume();
}

void motorStop() {
  noInterrupts();
  armed = false;
  commandTicks = loopTicks = 0;
  demand = output = 0;
  outputOff();
  interrupts();
  fault = "disarmed";
}

bool motorArm() {
  motorStop();
  if (!ready || fabsf(angleNow) > 5) { fault = "center_or_sensor"; return false; }
  noInterrupts();
  timedOut = false;
  commandTicks = 100;
  loopTicks = 10;
  armed = true;
  interrupts();
  fault = "none";
  return true;
}

bool motorForce(int force) {
  if (force < -1000 || force > 1000) { trip("invalid_force"); return false; }
  noInterrupts();
  const bool accepted = armed;
  if (accepted) { demand = force * (MAX_PWM / 1000); commandTicks = 100; }
  interrupts();
  return accepted;
}

void motorUpdate(float angle, bool healthy, bool connected) {
  angleNow = angle;
  ready = healthy && connected && isfinite(angle);
  if (timedOut) { timedOut = false; trip("timeout"); }
  if (!ready) { if (armed) trip("sensor_or_usb"); return; }
  if (!armed) return;
  if (fabsf(angle) >= TRAVEL_LIMIT) { trip("travel_limit"); return; }
  noInterrupts();
  if (armed) {
    loopTicks = 10;
    // Remove old-direction drive immediately. Ramping it down slowly can
    // accelerate the wheel past center after the host requests braking.
    if (output * demand < 0) {
      outputOff();
      output = 0;
      interrupts();
      return; // one complete loop at zero before applying the new direction
    }
    // Reductions take effect immediately; only increases are slew-limited.
    const float next = fabsf(demand) < fabsf(output) ? demand :
        output + constrain(demand - output, -0.1f, 0.1f);
    if (next == 0) {
      outputOff();
      output = 0;
    } else {
      if (output == 0) {
        // Bench tests established DIR HIGH turns LEFT.
        digitalWrite(DIR_PIN, next < 0 ? HIGH : LOW);
        Timer3.setCompare(TIMER_CH2, 0);
        pinMode(PWM_PIN, PWM);
      }
      Timer3.setCompare(TIMER_CH2, Timer3.getOverflow() * fabsf(next) / 100);
      output = next;
    }
  }
  interrupts();
}

bool motorArmed() { return armed; }
const char* motorFault() { return fault; }
float motorOutput() { return armed ? output : 0; }
