"""Closed-loop flight under simulated GNSS interference (docs/rl-response.md).

The Round-2 sensor layer (`sortie.sensors`) renders sensors AFTER a flight has been flown, so
an attack there changes what the sensors report but never where the drone goes. This package
closes the loop: every 0.1 s tick the true state produces sensor readings, a small navigator
turns them into a position estimate (GNSS, or dead reckoning on airspeed + compass + a wind
estimate), and `sortie.vehicle.step` steers on that ESTIMATE while the truth moves with real
kinematics and wind. A spoofed drone therefore really flies off course.

Simulation only: it models effects on a receiver, nothing about transmitters.
"""
