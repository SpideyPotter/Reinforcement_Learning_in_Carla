#include "console.h"

#include <USBComposite.h>
#include <libmaple/nvic.h>
#include <math.h>
#include <string.h>

#include "config.h"
#include "settings.h"
#include "motor.h"

extern USBCompositeSerial CompositeSerial;

static Inputs* in = nullptr;
static char line[64];
static uint8_t lineLen = 0;
static bool lineOverflow = false;
static bool streaming = false;
static uint32_t lastStreamMs = 0;

static USBCompositeSerial& out() { return CompositeSerial; }

static void printHelp() {
  out().println(
      "Commands:\n"
      "  ffb arm|off|status      explicit arm within 5 degrees of center\n"
      "  ffb force <-1000..1000> signed force; refresh within 100 ms\n"
      "  status                 show sensors, outputs and settings\n"
      "  stream on|off          print live values every 50 ms\n"
      "  i2c                    scan the I2C bus and show AS5600 diagnostics\n"
      "  tare                   re-zero the brake (foot off the pedal)\n"
      "  center                 current wheel position becomes center\n"
      "  cal accel_rest         store current pot reading as released\n"
      "  cal accel_press        store current pot reading as floored\n"
      "  cal brake_max          store current brake force as 100%\n"
      "  set <key> <value>      keys: range ratio invert accel_rest accel_press\n"
      "                         accel_dz brake_max brake_dz brake_gamma\n"
      "  save                   write settings to flash\n"
      "  load                   reload settings from flash\n"
      "  defaults               restore factory defaults (not saved)\n"
      "  reboot                 restart the controller");
}

static void printStatus() {
  Steering& s = in->steering;
  out().print("steer: raw=");   out().print(s.raw());
  out().print(" deg=");         out().print(s.wheelDeg(), 1);
  out().print(" out=");         out().print(s.value(), 3);
  out().print(" magnet=");      out().print(AS5600::magnetName(s.magnet()));
  out().print(" i2c_errors=");  out().print(s.errorCount());
  out().println(s.fault() ? " FAULT" : "");

  out().print("accel: raw=");   out().print(in->accel.raw(), 1);
  out().print(" out=");         out().println(in->accel.value(), 3);

  out().print("brake: delta="); out().print(in->brake.raw(), 0);
  out().print(" offset=");      out().print(in->brake.offset());
  out().print(" out=");         out().print(in->brake.value(), 3);
  out().println(in->brake.fault() ? " FAULT (no HX711 data)" : "");

  out().print("settings: range=");  out().print(settings.steerRangeDeg, 0);
  out().print(" ratio=");           out().print(settings.steerRatio, 3);
  out().print(" invert=");          out().print(settings.steerInvert);
  out().print(" center=");          out().println(settings.steerCenter);
  out().print("          accel_rest="); out().print(settings.accelRest, 0);
  out().print(" accel_press=");     out().print(settings.accelPress, 0);
  out().print(" accel_dz=");        out().println(settings.accelDeadzone, 3);
  out().print("          brake_max=");  out().print(settings.brakeMax, 0);
  out().print(" brake_dz=");        out().print(settings.brakeDeadzone, 3);
  out().print(" brake_gamma=");     out().println(settings.brakeGamma, 2);
}

static void i2cDiag() {
  out().print("I2C scan (SCL PB6, SDA PB7):");
  uint8_t found = 0;
  for (uint8_t addr = 0x08; addr < 0x78; addr++) {
    if (AS5600::probe(addr)) {
      out().print(" 0x"); out().print(addr, HEX);
      found++;
    }
  }
  out().println(found ? "" : " nothing answered (check power, SDA/SCL, GND)");

  uint8_t status, agc;
  uint16_t magnitude, raw;
  AS5600& s = in->steering.sensor();
  if (!s.readDiag(status, agc, magnitude) || !s.readRaw(raw)) {
    out().println("AS5600 (0x36): no response");
    return;
  }
  out().print("AS5600: raw="); out().print(raw);
  out().print(" status=0x");   out().print(status, HEX);
  out().print(" MD=");         out().print((status & 0x20) != 0);
  out().print(" ML=");         out().print((status & 0x10) != 0);
  out().print(" MH=");         out().print((status & 0x08) != 0);
  out().print(" agc=");        out().print(agc);
  out().print(" magnitude=");  out().println(magnitude);
  if (!(status & 0x20))     out().println("  -> no magnet detected: magnet missing or too far away");
  else if (status & 0x10)   out().println("  -> magnet too weak: move it closer (aim for 0.5-3 mm)");
  else if (status & 0x08)   out().println("  -> magnet too strong: move it further away");
  else                      out().println("  -> magnet OK");
}

static void printStream() {
  out().print("steer_deg=");  out().print(in->steering.wheelDeg(), 1);
  out().print(" steer=");     out().print(in->steering.value(), 3);
  out().print(" accel_raw="); out().print(in->accel.raw(), 0);
  out().print(" accel=");     out().print(in->accel.value(), 3);
  out().print(" brake_raw="); out().print(in->brake.raw(), 0);
  out().print(" brake=");     out().println(in->brake.value(), 3);
}

// Small decimal parser ("-12.5", "900"); avoids pulling ~6 KB of strtod into flash.
static bool parseFloat(const char* s, float& v) {
  if (!s || !*s) return false;
  bool neg = false;
  if (*s == '-' || *s == '+') neg = (*s++ == '-');
  float result = 0, scale = 0;
  bool digits = false;
  for (; *s; s++) {
    if (*s >= '0' && *s <= '9') {
      digits = true;
      if (scale) { result += (*s - '0') * scale; scale *= 0.1f; }
      else result = result * 10 + (*s - '0');
    } else if (*s == '.' && !scale) {
      scale = 0.1f;
    } else {
      return false;
    }
  }
  if (!digits) return false;
  v = neg ? -result : result;
  return true;
}

static void setKey(const char* key, const char* valStr) {
  float v;
  if (!key || !parseFloat(valStr, v)) { out().println("usage: set <key> <number>"); return; }

  if      (!strcmp(key, "range"))       { if (v < 90 || v > 3600) goto bad; settings.steerRangeDeg = v; }
  else if (!strcmp(key, "ratio"))       { if (v < 0.05f || v > 20) goto bad; settings.steerRatio = v; }
  else if (!strcmp(key, "invert"))      { settings.steerInvert = v != 0; }
  else if (!strcmp(key, "accel_rest"))  { settings.accelRest = v; }
  else if (!strcmp(key, "accel_press")) { settings.accelPress = v; }
  else if (!strcmp(key, "accel_dz"))    { if (v < 0 || v > 0.4f) goto bad; settings.accelDeadzone = v; }
  else if (!strcmp(key, "brake_max"))   { if (v == 0) goto bad; settings.brakeMax = v; }
  else if (!strcmp(key, "brake_dz"))    { if (v < 0 || v > 0.4f) goto bad; settings.brakeDeadzone = v; }
  else if (!strcmp(key, "brake_gamma")) { if (v < 0.2f || v > 5) goto bad; settings.brakeGamma = v; }
  else { out().println("unknown key (see help)"); return; }
  out().println("ok (not saved yet, type 'save')");
  return;
bad:
  out().println("value out of range");
}

static void calibrate(const char* what) {
  if (!what) { out().println("usage: cal accel_rest|accel_press|brake_max"); return; }
  if (!strcmp(what, "accel_rest")) {
    settings.accelRest = in->accel.raw();
  } else if (!strcmp(what, "accel_press")) {
    settings.accelPress = in->accel.raw();
  } else if (!strcmp(what, "brake_max")) {
    if (fabsf(in->brake.raw()) < 1000) { out().println("press the brake fully first"); return; }
    settings.brakeMax = in->brake.raw();
  } else {
    out().println("unknown target"); return;
  }
  out().println("ok (not saved yet, type 'save')");
}

static void runCommand(char* cmd) {
  char* argv[4] = {nullptr, nullptr, nullptr, nullptr};
  uint8_t argc = 0;
  for (char* tok = strtok(cmd, " \t"); tok && argc < 4; tok = strtok(nullptr, " \t")) argv[argc++] = tok;
  if (argc == 0) return;

  if (!strcmp(argv[0], "ffb")) {
    if (argc == 2 && !strcmp(argv[1], "arm")) motorArm();
    else if (argc == 2 && !strcmp(argv[1], "off")) motorStop();
    else if (argc == 3 && !strcmp(argv[1], "force")) {
      float value;
      if (parseFloat(argv[2], value) && isfinite(value) &&
          value >= -1000 && value <= 1000 && value == static_cast<int>(value))
        motorForce(static_cast<int>(value));
      else motorStop();
    } else if (!(argc == 2 && !strcmp(argv[1], "status"))) motorStop();
    out().print("FFB v=1 armed="); out().print(motorArmed() ? 1 : 0);
    out().print(" fault="); out().print(motorFault());
    out().print(" angle="); out().print(in->steering.wheelDeg(), 2);
    out().print(" pwm="); out().println(motorOutput(), 2);
    return;
  }
  if (!strcmp(argv[0], "motor")) {
    motorStop();
    out().println("bench pulses removed; use ffb arm / ffb force <-1000..1000> / ffb off");
    return;
  }
  motorStop();  // calibration, flash writes and diagnostics always disable motor

  if      (!strcmp(argv[0], "help"))     printHelp();
  else if (!strcmp(argv[0], "status"))   printStatus();
  else if (!strcmp(argv[0], "stream"))   streaming = argv[1] && !strcmp(argv[1], "on");
  else if (!strcmp(argv[0], "i2c"))      i2cDiag();
  else if (!strcmp(argv[0], "tare"))     out().println(in->brake.tare() ? "brake tared" : "tare failed: no HX711 data");
  else if (!strcmp(argv[0], "center"))   { in->steering.recenter(); out().println("centered (not saved yet, type 'save')"); }
  else if (!strcmp(argv[0], "cal"))      calibrate(argv[1]);
  else if (!strcmp(argv[0], "set"))      setKey(argv[1], argv[2]);
  else if (!strcmp(argv[0], "save"))     out().println(settingsSave() ? "saved" : "SAVE FAILED");
  else if (!strcmp(argv[0], "load"))     out().println(settingsLoad() ? "loaded" : "no valid settings in flash, using defaults");
  else if (!strcmp(argv[0], "defaults")) { settingsDefaults(); out().println("defaults restored (not saved yet)"); }
  else if (!strcmp(argv[0], "reboot"))   { out().println("rebooting"); delay(50); nvic_sys_reset(); }
  else out().println("unknown command, type 'help'");
}

void consoleBegin(Inputs& inputs) { in = &inputs; }

void consolePoll(uint32_t nowMs) {
  uint8_t budget = 64;
  while (budget-- && CompositeSerial.available()) {
    int c = CompositeSerial.read();
    if (c < 0) break;
    if (c == '\r' || c == '\n') {
      if (lineOverflow) {
        motorStop();
        lineOverflow = false;
        lineLen = 0;
        out().println("ERROR line too long; motor stopped");
        continue;
      }
      if (lineLen) {
        line[lineLen] = '\0';
        bool machine = !strncmp(line, "ffb ", 4);
        if (!machine) out().println();
        runCommand(line);
        if (machine) { lineLen = 0; continue; }
        lineLen = 0;
      }
      out().print("> ");
    } else if (lineOverflow) {
      continue;
    } else if ((c == 8 || c == 127) && lineLen) {
      lineLen--;
    } else if (c >= 32 && c < 127 && lineLen < sizeof(line) - 1) {
      line[lineLen++] = static_cast<char>(c);
    } else if (c >= 32 && c < 127) {
      lineOverflow = true;
      motorStop();
    }
  }

  if (streaming && nowMs - lastStreamMs >= STREAM_PERIOD_MS) {
    lastStreamMs = nowMs;
    printStream();
  }
}
