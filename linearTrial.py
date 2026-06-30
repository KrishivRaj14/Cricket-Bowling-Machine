from gpiozero import OutputDevice, PWMOutputDevice
import spidev
import time

d = 0

IN1 = OutputDevice(17)
IN2 = OutputDevice(27)
ENA = PWMOutputDevice(22, frequency=1000)

# Calibrated ADC values
ADC_MIN = 54
ADC_MAX = 493
STROKE_INCHES = 12.0
TOLERANCE = 5
TIMEOUT = 60
SPEED = 1.0  # max speed (0.0 to 1.0)

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000

def read_adc():
    r = spi.xfer2([1, (8 + 0) << 4, 0])
    return ((r[1] & 3) << 8) + r[2]

def stop():
    IN1.off()
    IN2.off()
    ENA.value = 0

def extend():
    IN1.on()
    IN2.off()
    ENA.value = SPEED

def retract():
    IN1.off()
    IN2.on()
    ENA.value = SPEED

def inches_to_adc(inches):
    inches = max(0, min(STROKE_INCHES, inches))
    ratio = inches / STROKE_INCHES
    return int(ADC_MIN + ratio * (ADC_MAX - ADC_MIN))

def adc_to_inches(adc):
    adc = max(ADC_MIN, min(ADC_MAX, adc))
    ratio = (adc - ADC_MIN) / (ADC_MAX - ADC_MIN)
    return round(ratio * STROKE_INCHES, 2)

def move_to(target_inches):
    target_adc = inches_to_adc(target_inches)
    start_time = time.time()
    print(f"Moving to {target_inches} inches...")

    while True:
        current_adc = read_adc()
        current_inches = adc_to_inches(current_adc)
        error = target_adc - current_adc

        print(f"Position: {current_inches}\" | ADC: {current_adc} | Error: {error}", end="\r")

        if abs(error) <= TOLERANCE:
            stop()
            print(f"\nReached {current_inches} inches!")
            return

        if error > 0:
            extend()
        else:
            retract()

        if time.time() - start_time > TIMEOUT:
            stop()
            print(f"\nTimeout! Stopped at {current_inches} inches.")
            return

        time.sleep(0.05)

# Move to x inches
move_to(d)

stop()
spi.close()
