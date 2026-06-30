import speech_recognition as sr
import sounddevice
from gpiozero import OutputDevice, PWMOutputDevice
import spidev
import time
import random
# ============================================================
#  EVERY TUNABLE VALUE LIVES HERE  -- change anything you like
# ============================================================
# ---- Length presets (servo 1), inches -- TRUE length at NO swing ----
LEN_SHORT_BALL  = 7.5
LEN_BOUNCER     = 8
LEN_GOOD_LENGTH = 7
LEN_FULL        = 6.5
# ---- Swing center (servo 2), inches ----
SWING_CENTER    = 5.4        # no swing
# ---- Swing extremes, inches ----
SWING_IN_MAX    = 0.0        # full inswing edge
SWING_OUT_MAX   = 10.8        # full outswing edge
# ---- Inswing levels (between center 4.8 and 0). Even thirds by default. ----
#      Level 3 = most extreme (closest to 0).
INSWING_1 = 3.6
INSWING_2 = 1.8
INSWING_3 = 0.0
# ---- Outswing levels (between center 4.8 and 9.6). Even thirds by default. ----
#      Level 3 = most extreme (closest to 9.6).
OUTSWING_1 = 7.2
OUTSWING_2 = 9
OUTSWING_3 = 10.8
# ---- Length/swing coupling ----
#  actual_length = base_length - COUPLING_RATIO * abs(swing - SWING_CENTER)
#  (length gets SHORTER as swing moves to an extreme; same as old code)
COUPLING_RATIO  = 0.16
# ---- Actuator calibration (ADC readings) ----
LENGTH_ADC_MIN = 54
LENGTH_ADC_MAX = 493
SWING_ADC_MIN  = 54          # RECALIBRATE for swing actuator if needed
SWING_ADC_MAX  = 493         # RECALIBRATE for swing actuator if needed
STROKE_INCHES = 12.0
# ---- Motion tuning ----
TOLERANCE   = 2              # ADC units "close enough"
TIMEOUT     = 60             # seconds max per move
FULL_SPEED  = 1.0            # PWM 0..1
# ---- Speech ----
ENERGY_THRESHOLD = 400
SPEECH_LANG      = "en-EN"

# ============================================================
#  SIMULATION / SCENARIO SETTINGS  -- all tunable
# ============================================================
BALLS_PER_OVER = 6           # how many balls bowled per scenario command
DELAY_BETWEEN_BALLS = 10.5      # seconds to wait between balls (0 = back to back)

# Length-type probabilities per scenario. Each set should sum to ~1.0.
# Keys must be one of: "full", "good", "short", "bouncer"
POWERPLAY_PROBS = {
    "full":    0.44,
    "good":    0.44,
    "short":   0.06,
    "bouncer": 0.06,
}
MIDDLE_PROBS = {
    "good":    0.55,
    "short":   0.25,
    "full":    0.10,
    "bouncer": 0.10,
}
DEATH_PROBS = {
    "full":    0.30,
    "good":    0.25,
    "short":   0.25,
    "bouncer": 0.20,
}

# Max swing LEVEL allowed in each scenario (1, 2, or 3).
POWERPLAY_MAX_SWING_LEVEL = 3
MIDDLE_MAX_SWING_LEVEL    = 2
DEATH_MAX_SWING_LEVEL     = 1

# Chance that a given ball has NO swing at all (0.0 - 1.0).
# Powerplay rarely no-swing; others more often.
POWERPLAY_NO_SWING_CHANCE = 0.05
MIDDLE_NO_SWING_CHANCE    = 0.30
DEATH_NO_SWING_CHANCE     = 0.25

# ============================================================
#  HARDWARE
# ============================================================
IN1 = OutputDevice(17)       # length channel
IN2 = OutputDevice(27)
ENA = PWMOutputDevice(22, frequency=1000)
IN3 = OutputDevice(5)        # swing channel
IN4 = OutputDevice(6)
ENB = PWMOutputDevice(13, frequency=1000)
spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000
rec = sr.Recognizer()
rec.energy_threshold = ENERGY_THRESHOLD
# ============================================================
#  ADC / CONVERSION HELPERS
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
        self.name = name; self.channel = channel
        self.in_a = in_a; self.in_b = in_b; self.en = en
        self.adc_min = adc_min; self.adc_max = adc_max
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
length = Actuator("LENGTH", 0, IN1, IN2, ENA, LENGTH_ADC_MIN, LENGTH_ADC_MAX)
swing  = Actuator("SWING",  1, IN3, IN4, ENB, SWING_ADC_MIN,  SWING_ADC_MAX)
# ============================================================
#  COMMAND TABLES (built from the variables above)
# ============================================================
LENGTH_PRESETS = {
    "short":      LEN_SHORT_BALL,
    "bouncer":    LEN_BOUNCER,
    "good":       LEN_GOOD_LENGTH,   # "good length"
    "woodland":   LEN_GOOD_LENGTH,
    "football":   LEN_FULL,
    "full":       LEN_FULL,
}
SWING_PRESETS = {
    ("inswing", 1):  INSWING_1,
    ("inswing", 2):  INSWING_2,
    ("inswing", 3):  INSWING_3,
    ("outswing", 1): OUTSWING_1,
    ("outswing", 2): OUTSWING_2,
    ("outswing", 3): OUTSWING_3,
}
# Maps a length-type key (used in scenario probs) to its preset inches.
LENGTH_TYPE_INCHES = {
    "full":    LEN_FULL,
    "good":    LEN_GOOD_LENGTH,
    "short":   LEN_SHORT_BALL,
    "bouncer": LEN_BOUNCER,
}
# ============================================================
#  MOVE BOTH SERVOS TOGETHER TO FINAL TARGETS
# ============================================================
def move_both(length_target_in, swing_target_in):
    len_tgt = inches_to_adc(length_target_in, length.adc_min, length.adc_max)
    swg_tgt = inches_to_adc(swing_target_in,  swing.adc_min,  swing.adc_max)
    start = time.time()
    len_done = swg_done = False
    print(f"  -> length {round(length_target_in,2)}\"  swing {round(swing_target_in,2)}\"")
    while True:
        # length
        if not len_done:
            cur = length.position_adc()
            err = len_tgt - cur
            if abs(err) <= TOLERANCE:
                length.stop(); len_done = True
            else:
                length.drive(1 if err > 0 else -1, FULL_SPEED)
        # swing
        if not swg_done:
            cur = swing.position_adc()
            err = swg_tgt - cur
            if abs(err) <= TOLERANCE:
                swing.stop(); swg_done = True
            else:
                swing.drive(1 if err > 0 else -1, FULL_SPEED)
        if len_done and swg_done:
            print("  delivery set.")
            return
        if time.time() - start > TIMEOUT:
            length.stop(); swing.stop()
            print("  [!] timeout")
            return
        time.sleep(0.05)
# ============================================================
#  BOWL ONE DELIVERY  (length type + swing target already chosen)
# ============================================================
def bowl_delivery(base_length, swing_target, label=""):
    dist_from_center = abs(swing_target - SWING_CENTER)
    actual_length = base_length - COUPLING_RATIO * dist_from_center
    if label:
        print(f"  {label}")
    move_both(actual_length, swing_target)
# ============================================================
#  TURN A SPOKEN COMMAND INTO TARGETS  (manual single ball)
# ============================================================
def parse_and_bowl(text):
    t = text.lower()
    # --- find the length preset ---
    base_length = None
    length_name = None
    for key, val in LENGTH_PRESETS.items():
        if key in t:
            base_length = val
            length_name = key
            break
    if base_length is None:
        print("  Could not find a length (short / bouncer / good / full).")
        return
    # --- find swing direction + level (optional) ---
    swing_target = SWING_CENTER     # default: no swing
    swing_desc = "no swing"
    direction = None
    if "inswing" in t or "in swing" in t:
        direction = "inswing"
    elif "outswing" in t or "out swing" in t:
        direction = "outswing"
    if direction:
        level = None
        for n in (1, 2, 3):
            if str(n) in t:
                level = n
                break
        if level is None:
            print("  Heard swing but no level (1/2/3); using no swing.")
        else:
            swing_target = SWING_PRESETS[(direction, level)]
            swing_desc = f"{direction} {level}"
    # --- apply coupling: length compensates for swing distance from center ---
    dist_from_center = abs(swing_target - SWING_CENTER)
    actual_length = base_length - COUPLING_RATIO * dist_from_center
    print(f"  {length_name} ball, {swing_desc}")
    move_both(actual_length, swing_target)
# ============================================================
#  SCENARIO SIMULATION  -- bowl a full over from a recipe
# ============================================================
def pick_length_type(probs):
    """Weighted random choice of a length-type key from a probs dict."""
    types = list(probs.keys())
    weights = list(probs.values())
    return random.choices(types, weights=weights, k=1)[0]

def pick_swing(max_level, no_swing_chance):
    """Return (swing_target_inches, description)."""
    if random.random() < no_swing_chance:
        return SWING_CENTER, "no swing"
    direction = random.choice(["inswing", "outswing"])
    level = random.randint(1, max_level)
    return SWING_PRESETS[(direction, level)], f"{direction} {level}"

def bowl_over(scenario_name, probs, max_swing_level, no_swing_chance):
    print(f"\n=== {scenario_name.upper()} OVER ({BALLS_PER_OVER} balls) ===")
    for ball in range(1, BALLS_PER_OVER + 1):
        length_type = pick_length_type(probs)
        base_length = LENGTH_TYPE_INCHES[length_type]
        swing_target, swing_desc = pick_swing(max_swing_level, no_swing_chance)
        print(f"\nBall {ball}: {length_type} ball, {swing_desc}")
        bowl_delivery(base_length, swing_target)
        if DELAY_BETWEEN_BALLS > 0 and ball < BALLS_PER_OVER:
            time.sleep(DELAY_BETWEEN_BALLS)
    print(f"\n=== Over complete ===")

def handle_scenario(t):
    """Check spoken text for a scenario keyword. Returns True if handled."""
    if "powerplay" in t or "power play" in t:
        bowl_over("powerplay", POWERPLAY_PROBS,
                  POWERPLAY_MAX_SWING_LEVEL, POWERPLAY_NO_SWING_CHANCE)
        return True
    if "middle" in t:
        bowl_over("middle overs", MIDDLE_PROBS,
                  MIDDLE_MAX_SWING_LEVEL, MIDDLE_NO_SWING_CHANCE)
        return True
    if "death" in t:
        bowl_over("death over", DEATH_PROBS,
                  DEATH_MAX_SWING_LEVEL, DEATH_NO_SWING_CHANCE)
        return True
    return False
# ============================================================
#  VOICE LOOP
# ============================================================
def recognize_speech():
    with sr.Microphone() as source:
        rec.adjust_for_ambient_noise(source, duration=1)
        print("\nListening...")
        try:
            audio = rec.listen(source)          # no timeout -> waits forever
        except sr.WaitTimeoutError:
            return
    try:
        text = rec.recognize_google(audio, language=SPEECH_LANG)
        print(f"You said: {text}")
        t = text.lower()
        # Scenario commands take priority; fall back to single-ball command.
        if not handle_scenario(t):
            parse_and_bowl(text)
    except sr.UnknownValueError:
        print("  Could not understand the audio")
    except sr.RequestError as e:
        print(f"  Speech API error: {e}")
def main():
    print("=" * 50)
    print("  VOICE BOWLING CONTROL")
    print("  Single ball:  'short ball inswing 1'")
    print("                'full ball outswing 3'")
    print("                'good length no swing'")
    print("  Scenarios:    'powerplay'  'middle overs'  'death over'")
    print("  Ctrl+C to quit.")
    print("=" * 50)
    try:
        while True:
            recognize_speech()
    except KeyboardInterrupt:
        pass
    finally:
        length.stop(); swing.stop()
        spi.close()
        print("\nStopped safely.")
if __name__ == "__main__":
    main()
