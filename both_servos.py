from gpiozero import OutputDevice, PWMOutputDevice
import spidev
import time

# ── Targets (inches) ──
length_target = 6
swing_target  = 5.7

# ── Length actuator (L298N channel A) ──
IN1 = OutputDevice(17)
IN2 = OutputDevice(27)
ENA = PWMOutputDevice(22, frequency=1000)

# ── Swing actuator (L298N channel B) ──
IN3 = OutputDevice(5)
IN4 = OutputDevice(6)
ENB = PWMOutputDevice(13, frequency=1000)

# ── Calibrated ADC values ──
# Length actuator (MCP3008 CH0)
LENGTH_ADC_MIN = 54
LENGTH_ADC_MAX = 493
# Swing actuator (MCP3008 CH1) — RECALIBRATE these for the swing actuator!
SWING_ADC_MIN = 54
SWING_ADC_MAX = 493

STROKE_INCHES = 12.0
TOLERANCE = 5
TIMEOUT = 60
SPEED = 1.0

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000

def read_adc(channel):
    r = spi.xfer2([1, (8 + channel) << 4, 0])
    return ((r[1] & 3) << 8) + r[2]

# ── Length actuator motion ──
def length_stop():
    IN1.off(); IN2.off(); ENA.value = 0

def length_extend():
    IN1.on(); IN2.off(); ENA.value = SPEED

def length_retract():
    IN1.off(); IN2.on(); ENA.value = SPEED

# ── Swing actuator motion ──
def swing_stop():
    IN3.off(); IN4.off(); ENB.value = 0

def swing_extend():
    IN3.on(); IN4.off(); ENB.value = SPEED

def swing_retract():
    IN3.off(); IN4.on(); ENB.value = SPEED

def inches_to_adc(inches, adc_min, adc_max):
    inches = max(0, min(STROKE_INCHES, inches))
    ratio = inches / STROKE_INCHES
    return int(adc_min + ratio * (adc_max - adc_min))

def adc_to_inches(adc, adc_min, adc_max):
    adc = max(adc_min, min(adc_max, adc))
    ratio = (adc - adc_min) / (adc_max - adc_min)
    return round(ratio * STROKE_INCHES, 2)

def move_to(name, channel, adc_min, adc_max,
            extend_fn, retract_fn, stop_fn, target_inches):
    target_adc = inches_to_adc(target_inches, adc_min, adc_max)
    start_time = time.time()
    print(f"\n[{name}] Moving to {target_inches} inches...")

    while True:
        current_adc = read_adc(channel)
        current_inches = adc_to_inches(current_adc, adc_min, adc_max)
        error = target_adc - current_adc

        print(f"[{name}] Position: {current_inches}\" | ADC: {current_adc} | Error: {error}", end="\r")

        if abs(error) <= TOLERANCE:
            stop_fn()
            print(f"\n[{name}] Reached {current_inches} inches!")
            return

        if error > 0:
            extend_fn()
        else:
            retract_fn()

        if time.time() - start_time > TIMEOUT:
            stop_fn()
            print(f"\n[{name}] Timeout! Stopped at {current_inches} inches.")
            return

        time.sleep(0.05)

# ── Move both actuators ──
move_to("LENGTH", 0, LENGTH_ADC_MIN, LENGTH_ADC_MAX,
        length_extend, length_retract, length_stop, length_target)

move_to("SWING", 1, SWING_ADC_MIN, SWING_ADC_MAX,
        swing_extend, swing_retract, swing_stop, swing_target)

length_stop()
swing_stop()
spi.close()
