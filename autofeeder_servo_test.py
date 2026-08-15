from gpiozero import Servo
from time import sleep

servo = Servo(18)  # GPIO18, physical pin 12 - uses default lgpio backend on Pi 5

print("Moving slightly toward one side...")
servo.value = -0.25
sleep(1.5)

print("Back to center")
servo.value = 0
sleep(1.5)
