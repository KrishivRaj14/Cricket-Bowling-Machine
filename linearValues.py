from gpiozero import OutputDevice, PWMOutputDevice
import time

IN1 = OutputDevice(17)
IN2 = OutputDevice(27)
ENA = PWMOutputDevice(22, frequency=1000)

def extend():
    IN1.on()
    IN2.off()
    ENA.value = 0.8

def stop():
    IN1.off()
    IN2.off()
    ENA.value = 0

# Extend for 3 seconds
print("Extending...")
extend()
time.sleep(3)
stop()
print("Stopped!")
