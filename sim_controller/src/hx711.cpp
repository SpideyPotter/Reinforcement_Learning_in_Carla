#include "hx711.h"

void HX711::begin() {
  pinMode(dt_, INPUT);
  pinMode(sck_, OUTPUT);
  digitalWrite(sck_, LOW);   // SCK high for >60 us would power the chip down
}

int32_t HX711::read() {
  uint32_t v = 0;
  noInterrupts();            // keep the clock pulses short and uninterrupted
  for (int i = 0; i < 24; i++) {
    digitalWrite(sck_, HIGH);
    delayMicroseconds(1);
    v = (v << 1) | digitalRead(dt_);
    digitalWrite(sck_, LOW);
    delayMicroseconds(1);
  }
  digitalWrite(sck_, HIGH);  // 25th pulse: next conversion = channel A, gain 128
  delayMicroseconds(1);
  digitalWrite(sck_, LOW);
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;  // sign-extend 24-bit two's complement
  return static_cast<int32_t>(v);
}
