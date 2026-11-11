"""Standalone Pi BNO085 I2C test. Ctrl+C to quit.

Requires adafruit-blinka and adafruit-circuitpython-bno08x.
I2C bus speed is set via /boot/firmware/config.txt on Raspberry Pi OS.
"""
import time
import board
import busio
from adafruit_bno08x import (
    BNO_REPORT_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER,
)
from adafruit_bno08x.i2c import BNO08X_I2C

bus = busio.I2C(board.SCL, board.SDA)
imu = BNO08X_I2C(bus)
for feature in (BNO_REPORT_ROTATION_VECTOR,
                BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER):
    imu.enable_feature(feature, 40000)  # request 25 Hz reports
time.sleep(0.5)
print('BNO085 ready. Gently tilt the IMU; Ctrl+C to stop.')
while True:
    time.sleep(0.10)
    q = imu.quaternion
    g = imu.gyro
    a = imu.acceleration
    if q is not None and g is not None and a is not None:
        print('quat (i,j,k,w):', tuple(round(x, 3) for x in q),
              'gyro rad/s:', tuple(round(x, 3) for x in g),
              'accel m/s2:', tuple(round(x, 3) for x in a))
