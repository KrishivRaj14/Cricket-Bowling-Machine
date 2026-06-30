from gpiozero import OutputDevice, PWMOutputDevice
import spidev
import time

# ============================================================
#  CONFIG
# ============================================================
CENTER_INCHES = 5.7          # swing "center" reference point
COUPLING_RATIO = 0.1           # length moves this fraction of swing's distance-to-center change
                             #   change this to tune how much length follows swing

# ── Targets (edit these, like before) ──
length_target = 5          # used by the solo length move
swing_target  = 5.7          # used by the coupled swing move (length follows automatically)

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
MAX_SPEED = 1.0
MIN_SPEED = 0.30             # slowest PWM that still moves an actuator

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
        speed = max(MIN_SPEED, min(MAX_SPEED, speed))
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

        length.drive(1 if err > 0 else -1, MAX_SPEED)

        if time.time() - start > TIMEOUT:
            length.stop()
            print(f"\n[LENGTH] Timeout at {cur_in}\"")
            return
        time.sleep(0.05)

# ============================================================
#  MOVE SWING  (length follows in real time, coupled)
#
#  Coupling logic:
#    length_target_in = length_start_in
#         - COUPLING_RATIO * (current_dist_to_center - start_dist_to_center)
#
#    dist_to_center = abs(swing_in - CENTER_INCHES)
#    - swing moving TOWARD center   -> dist decreases -> length gets SHORTER
#    - swing moving AWAY from center -> dist increases -> length gets LONGER
#    Crossing center is handled automatically because dist_to_center
#    is recomputed live every loop.
# ============================================================
def move_swing(target_inches):
    swing_tgt = inches_to_adc(target_inches, swing.adc_min, swing.adc_max)

    length_start_in = length.position_in()
    swing_start_in  = swing.position_in()
    start_dist_to_center = abs(swing_start_in - CENTER_INCHES)

    start = time.time()
    print(f"\n[SWING] Moving to {target_inches}\"  (length couples @ {COUPLING_RATIO}x)")

    while True:
        # ---- SWING control ----
        swing_cur = swing.position_adc()
        swing_err = swing_tgt - swing_cur
        swing_in_now = adc_to_inches(swing_cur, swing.adc_min, swing.adc_max)
        swing_done = abs(swing_err) <= TOLERANCE

        # ---- LENGTH target, recomputed live from swing's distance-to-center ----
        cur_dist_to_center = abs(swing_in_now - CENTER_INCHES)
        length_target_in = length_start_in - COUPLING_RATIO * (
            cur_dist_to_center - start_dist_to_center)
        length_tgt_adc = inches_to_adc(length_target_in, length.adc_min, length.adc_max)

        length_cur = length.position_adc()
        length_err = length_tgt_adc - length_cur
        length_done = abs(length_err) <= TOLERANCE

        # ---- Drive SWING at full speed ----
        if swing_done:
            swing.stop()
        else:
            swing.drive(1 if swing_err > 0 else -1, MAX_SPEED)

        # ---- Drive LENGTH so it tracks its live target ----
        if length_done:
            length.stop()
        else:
            length_speed = MAX_SPEED * COUPLING_RATIO
            length.drive(1 if length_err > 0 else -1, length_speed)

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
#  DEMO  --  edit these calls to taste
# ============================================================
if __name__ == "__main__":
    # Move length by itself (swing unaffected):
    move_length(length_target)

    # Move swing; length follows automatically:
    move_swing(swing_target)

    length.stop()
    swing.stop()
    spi.close()
