# Continuously reads the MPU6050 and prints the vertical tilt angle.
# 0 degrees = perfectly upright/vertical.
# Positive = tilted one way, negative = tilted the other way.
#
# Install first:
#   pip install mpu6050-raspberrypi --break-system-packages
#
# Wiring: VCC->3.3V, GND->GND, SCL->GPIO3(Pin5), SDA->GPIO2(Pin3)

import time
import math
from mpu6050 import mpu6050

sensor = mpu6050(0x68)   # default I2C address

print("Reading tilt angle continuously. Ctrl+C to stop.\n")

try:
    while True:
        accel = sensor.get_accel_data()

        x = accel['x']
        y = accel['y']
        z = accel['z']

        # Tilt around the X axis (often called "roll" - tilting left/right)
        x_tilt_rad = math.atan2(y, z)
        x_tilt_deg = math.degrees(x_tilt_rad)

        # Tilt around the Y axis (often called "pitch" - tilting forward/back)
        y_tilt_rad = math.atan2(-x, math.sqrt(y*y + z*z))
        y_tilt_deg = math.degrees(y_tilt_rad)

        print(f"X tilt: {x_tilt_deg:+.1f} deg   Y tilt: {y_tilt_deg:+.1f} deg")

        time.sleep(0.2)   # read 5 times per second

except KeyboardInterrupt:
    print("\nStopped.")
