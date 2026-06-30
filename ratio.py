from gpiozero import OutputDevice, PWMOutputDevice
import spidev
import time

# ============================================================
#  CONFIG
# ============================================================
CENTER_INCHES = 5.4
COUPLING_RATIO = 0.16

# -- Targets (edit these, like before) --
length_target = 7
swing_target  = 3.5


# -- Length actuator (L298N channel A) --
IN1 = OutputDevice(17)
IN2 = OutputDevice(27)
ENA = PWMOutputDevice(22, frequency=1000)

# -- Swing actuator (L298N channel B) --
IN3 = OutputDevice(5)
IN4 = OutputDevice(6)
ENB = PWMOutputDevice(13, frequency=1000)

# -- Calibrated ADC values --
LENGTH_ADC_MIN = 54
LENGTH_ADC_MAX = 493
SWING_ADC_MIN = 54           # RECALIBRATE for swing actuator
SWING_ADC_MAX = 493          # RECALIBRATE for swing actuator

STROKE_INCHES = 12.0
TOLERANCE = 5
TIMEOUT = 60

# Speeds (PWM 0..1). Actuators stall below ~0.5, so we never drive lower.
FULL_SPEED   = 1.0           # swing / solo length speed
BURST_SPEED  = 1.0           # usable speed for length's coupled nudges (>=0.5)

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000

# ============================================================
#  HELPERS
# ============================================================
def read_adc(channel):
    r = spi.xfer2([1, (8 + channel) << 4, 0])
    return ((r[1] & 3) << 8) + r[2]

def inches_to_adc(inches, adc_min, adc_max):
    inches = max(0, min(STROKE_INCHES, inches))
    ratio = inches / STROKE_INCHES
    return int(adc_min + ratio * (adc_max - adc_min))

def adc_to_inches(adc, adc_min, adc_max):
    adc = max(adc_min, min(adc_max, adc))
    ratio = (adc - adc_min) / (adc_max - adc_min)
    return round(ratio * STROKE_INCHES, 2)

class Actuator:
    def __init__(self, name, channel, in_a, in_b, en, adc_min, adc_max):
        self.name = name
        self.channel = channel
        self.in_a = in_a
        self.in_b = in_b
        self.en = en
        self.adc_min = adc_min
        self.adc_max = adc_max

    def stop(self):
        self.in_a.off(); self.in_b.off(); self.en.value = 0

    def drive(self, direction, speed):
        if direction > 0:
            self.in_a.on(); self.in_b.off()
        else:
            self.in_a.off(); self.in_b.on()
        self.en.value = speed

    def position_adc(self):
        return read_adc(self.channel)

    def position_in(self):
        return adc_to_inches(self.position_adc(), self.adc_min, self.adc_max)

length = Actuator("LENGTH", 0, IN1, IN2, ENA, LENGTH_ADC_MIN, LENGTH_ADC_MAX)
swing  = Actuator("SWING",  1, IN3, IN4, ENB, SWING_ADC_MIN,  SWING_ADC_MAX)

# ============================================================
#  MOVE LENGTH ALONE  (independent, swing untouched)
# ============================================================
def move_length(target_inches):
    target_adc = inches_to_adc(target_inches, length.adc_min, length.adc_max)
    start = time.time()
    print(f"\n[LENGTH] Moving to {target_inches}\" (independent)")

    while True:
        cur = length.position_adc()
        err = target_adc - cur
        cur_in = adc_to_inches(cur, length.adc_min, length.adc_max)
        print(f"[LENGTH] {cur_in}\" | ADC {cur} | err {err}    ", end="\r")

        if abs(err) <= TOLERANCE:
            length.stop()
            print(f"\n[LENGTH] Reached {cur_in}\"")
            return

        length.drive(1 if err > 0 else -1, FULL_SPEED)

        if time.time() - start > TIMEOUT:
            length.stop()
            print(f"\n[LENGTH] Timeout at {cur_in}\"")
            return
        time.sleep(0.05)

# ============================================================
#  MOVE SWING  (length follows in real time via short bursts)
#
#  Length can't run at a constant 0.1x crawl (it stalls and beeps).
#  Instead length stays STOPPED until its live target drifts more than
#  a deadband away, then it fires a short burst at BURST_SPEED to catch
#  up, then stops again. This keeps it tracking swing without stalling.
#
#  dist_to_center = abs(swing_in - CENTER_INCHES)
#    - swing TOWARD center   -> length SHORTER
#    - swing AWAY from center -> length LONGER
#  Recomputed every loop, so crossing center reverses length automatically.
# ============================================================
LENGTH_DEADBAND = 4          # ADC units; length only nudges if error exceeds this

def move_swing(target_inches):
    swing_tgt = inches_to_adc(target_inches, swing.adc_min, swing.adc_max)

    length_start_in = length.position_in()
    swing_start_in  = swing.position_in()
    start_dist_to_center = abs(swing_start_in - CENTER_INCHES)

    start = time.time()
    print(f"\n[SWING] Moving to {target_inches}\"  (length couples @ {COUPLING_RATIO}x, burst mode)")

    while True:
        # ---- SWING control (full speed) ----
        swing_cur = swing.position_adc()
        swing_err = swing_tgt - swing_cur
        swing_in_now = adc_to_inches(swing_cur, swing.adc_min, swing.adc_max)
        swing_done = abs(swing_err) <= TOLERANCE

        if swing_done:
            swing.stop()
        else:
            swing.drive(1 if swing_err > 0 else -1, FULL_SPEED)

        # ---- LENGTH live target from swing's distance-to-center ----
        cur_dist_to_center = abs(swing_in_now - CENTER_INCHES)
        length_target_in = length_start_in - COUPLING_RATIO * (
            cur_dist_to_center - start_dist_to_center)
        length_tgt_adc = inches_to_adc(length_target_in, length.adc_min, length.adc_max)

        length_cur = length.position_adc()
        length_err = length_tgt_adc - length_cur

        # ---- LENGTH burst control: stop inside deadband, else nudge ----
        if abs(length_err) <= LENGTH_DEADBAND:
            length.stop()
        else:
            length.drive(1 if length_err > 0 else -1, BURST_SPEED)

        length_done = abs(length_err) <= TOLERANCE

        print(f"SWING {swing_in_now}\"  "
              f"LENGTH {adc_to_inches(length_cur, length.adc_min, length.adc_max)}\" "
              f"(tgt {round(length_target_in,2)}\")   ", end="\r")

        if swing_done and length_done:
            swing.stop(); length.stop()
            print(f"\n[SWING] Done. Swing {swing_in_now}\", "
                  f"length {adc_to_inches(length_cur, length.adc_min, length.adc_max)}\"")
            return

        if time.time() - start > TIMEOUT:
            swing.stop(); length.stop()
            print(f"\n[SWING] Timeout.")
            return
        time.sleep(0.05)

# ============================================================
#  RUN  --  pick one
# ============================================================
if __name__ == "__main__":
    # Move length by itself (swing unaffected):
    move_length(length_target)

    # Move swing; length follows automatically:
    move_swing(swing_target)

    length.stop()
    swing.stop()
    spi.close()
