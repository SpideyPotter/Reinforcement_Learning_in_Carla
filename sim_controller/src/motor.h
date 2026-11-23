#pragma once
#include <Arduino.h>
void motorBegin();
void motorStop();
bool motorArm();
bool motorForce(int force); // -1000 left .. +1000 right, refresh within 100 ms
void motorUpdate(float angle, bool healthy, bool connected);
bool motorArmed();
const char* motorFault();
float motorOutput(); // signed PWM percent, positive = right
