"""Sensor layer for the GNSS jamming/spoofing detector (docs/nav-detector.md).

Turns a true flight from `sortie.engine.simulate` into what a small drone's sensors would
report: IMU, magnetometer heading, barometric altitude, airspeed and a GNSS receiver, with
optional simulated jamming or spoofing. Everything is seeded and pure: the same flight and
seed always give the same readings. Simulation only; nothing here touches a radio.
"""
