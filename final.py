import time
import random
import subprocess
import os
import sys
import contextlib
from collections import deque

@contextlib.contextmanager
def suppress_stderr():
    """Temporarily silence C-level stderr (ALSA/Jack spam)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)

import numpy as np
import cv2
import spidev
import speech_recognition as sr
from gpiozero import OutputDevice, PWMOutputDevice, Button
from ultralytics import YOLO

# =====================================================================
#  SPEAK HELPER
# =====================================================================
def speak(message):
    print(message)
    try:
        with suppress_stderr():
            subprocess.run(["espeak", message], check=False)
    except FileNotFoundError:
        print("  [!] espeak not found - install with: sudo apt install espeak")

# =====================================================================
#  BOWLING MACHINE SETTINGS  (from voice_bowling_control.py)
# =====================================================================
LEN_SHORT_BALL  = 7.5
LEN_BOUNCER     = 8
LEN_GOOD_LENGTH = 7
LEN_FULL        = 6.5

SWING_CENTER    = 5.4
SWING_IN_MAX    = 0.0
SWING_OUT_MAX   = 10.8

INSWING_1 = 3.6
INSWING_2 = 1.8
INSWING_3 = 0.0
OUTSWING_1 = 7.2
OUTSWING_2 = 9
OUTSWING_3 = 10.8

COUPLING_RATIO  = 0.16

LENGTH_ADC_MIN = 54
LENGTH_ADC_MAX = 493
SWING_ADC_MIN  = 54
SWING_ADC_MAX  = 493
STROKE_INCHES  = 12.0

ACT_TOLERANCE  = 2
ACT_TIMEOUT    = 60
ACT_FULL_SPEED = 1.0

ENERGY_THRESHOLD = 400
SPEECH_LANG      = "en-EN"

# ---- Scenario simulation settings ----
BALLS_PER_OVER = 6
DELAY_BETWEEN_BALLS = 0

POWERPLAY_PROBS = {"full": 0.44, "good": 0.44, "short": 0.06, "bouncer": 0.06}
MIDDLE_PROBS    = {"good": 0.55, "short": 0.25, "full": 0.10, "bouncer": 0.10}
DEATH_PROBS     = {"full": 0.30, "good": 0.25, "short": 0.25, "bouncer": 0.20}

POWERPLAY_MAX_SWING_LEVEL = 3
MIDDLE_MAX_SWING_LEVEL    = 2
DEATH_MAX_SWING_LEVEL     = 1

POWERPLAY_NO_SWING_CHANCE = 0.05
MIDDLE_NO_SWING_CHANCE    = 0.30
DEATH_NO_SWING_CHANCE     = 0.25

# =====================================================================
#  CRICKET COACHING SETTINGS  (from cricket_combined.py)
# =====================================================================
START_DELAY    = 0.4
WINDOW_SECONDS = 1.5

MOVE_RATIO_THRESHOLD = 0.08

HEAD_STILL_MIN = 0.17
HEAD_STILL_MAX = 0.6

CHECK_INTERVAL    = 0.5
WINDOW            = 8
TILT_COUNT_NEEDED = 6
GOOD_TILT_LIMIT   = 8.0
PAUSE_AFTER_BALL  = 5.0    # seconds of silence AFTER spoken feedback finishes,
                            # before stance monitoring resumes (real ball only)

POST_VOICE_COMMAND_PAUSE = 3.0   # seconds of silence after ANY voice command
                                  # finishes moving the actuators, before
                                  # stance monitoring resumes

SIDEON_RATIO_LIMIT  = 0.35
SIDEON_COUNT_NEEDED = 6

END_SESSION_PHRASE = "i'm done"   # spoken phrase that ends session + gives stats

CAMERA_INDEX   = 0
INFERENCE_SIZE = 480
CONFIDENCE     = 0.5
MODEL_PATH     = "yolo11n-pose.pt"

BEAM_PIN = 26

TRACK_KP = [0, 5, 6, 9, 10, 11, 12]
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

# =====================================================================
#  HARDWARE SETUP
# =====================================================================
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

print("Loading YOLO pose model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass
if not cap.isOpened():
    print("ERROR: camera not opening. Try CAMERA_INDEX = 1.")

beam = Button(BEAM_PIN, pull_up=True)
ball_event = {"broken": False}
def on_beam_break():
    ball_event["broken"] = True
beam.when_pressed = on_beam_break

# =====================================================================
#  SESSION STATS  (tracked across the whole run, for the "I'm done" summary)
# =====================================================================
stats = {
    "balls_played": 0,
    "tilt_good": 0, "tilt_bad": 0,
    "sideon_good": 0, "sideon_bad": 0,
    "move_good": 0, "move_bad": 0,
    "head_good": 0, "head_bad": 0,
}

def speak_session_stats():
    total = stats["balls_played"]
    msg = (
        f"Session summary. Total balls played: {total}. "
        f"Stance tilt: {stats['tilt_good']} good, {stats['tilt_bad']} bad. "
        f"Stance opening up: {stats['sideon_good']} good, {stats['sideon_bad']} bad. "
        f"Body movement: {stats['move_good']} good, {stats['move_bad']} bad. "
        f"Head stability: {stats['head_good']} good, {stats['head_bad']} bad."
    )
    speak(msg)

# =====================================================================
#  ACTUATOR HELPERS  (from voice_bowling_control.py)
# =====================================================================
def read_adc(channel):
    r = spi.xfer2([1, (8 + channel) << 4, 0])
    return ((r[1] & 3) << 8) + r[2]

def inches_to_adc(inches, adc_min, adc_max):
    inches = max(0, min(STROKE_INCHES, inches))
    ratio = inches / STROKE_INCHES
    return int(adc_min + ratio * (adc_max - adc_min))

class Actuator:
    def __init__(self, channel, in_a, in_b, en, adc_min, adc_max):
        self.channel = channel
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

length_act = Actuator(0, IN1, IN2, ENA, LENGTH_ADC_MIN, LENGTH_ADC_MAX)
swing_act  = Actuator(1, IN3, IN4, ENB, SWING_ADC_MIN, SWING_ADC_MAX)

LENGTH_PRESETS = {
    "short":    LEN_SHORT_BALL,
    "bouncer":  LEN_BOUNCER,
    "good":     LEN_GOOD_LENGTH,
    "woodland": LEN_GOOD_LENGTH,
    "football": LEN_FULL,
    "full":     LEN_FULL,
}
SWING_PRESETS = {
    ("inswing", 1):  INSWING_1,
    ("inswing", 2):  INSWING_2,
    ("inswing", 3):  INSWING_3,
    ("outswing", 1): OUTSWING_1,
    ("outswing", 2): OUTSWING_2,
    ("outswing", 3): OUTSWING_3,
}
LENGTH_TYPE_INCHES = {
    "full":    LEN_FULL,
    "good":    LEN_GOOD_LENGTH,
    "short":   LEN_SHORT_BALL,
    "bouncer": LEN_BOUNCER,
}

def move_both(length_target_in, swing_target_in):
    len_tgt = inches_to_adc(length_target_in, length_act.adc_min, length_act.adc_max)
    swg_tgt = inches_to_adc(swing_target_in,  swing_act.adc_min,  swing_act.adc_max)
    start = time.time()
    len_done = swg_done = False
    print(f"  -> length {round(length_target_in,2)}\"  swing {round(swing_target_in,2)}\"")
    while True:
        if not len_done:
            cur = length_act.position_adc()
            err = len_tgt - cur
            if abs(err) <= ACT_TOLERANCE:
                length_act.stop(); len_done = True
            else:
                length_act.drive(1 if err > 0 else -1, ACT_FULL_SPEED)
        if not swg_done:
            cur = swing_act.position_adc()
            err = swg_tgt - cur
            if abs(err) <= ACT_TOLERANCE:
                swing_act.stop(); swg_done = True
            else:
                swing_act.drive(1 if err > 0 else -1, ACT_FULL_SPEED)
        if len_done and swg_done:
            print("  delivery set.")
            return
        if time.time() - start > ACT_TIMEOUT:
            length_act.stop(); swing_act.stop()
            print("  [!] timeout")
            return
        time.sleep(0.05)

def bowl_delivery(base_length, swing_target, label=""):
    dist_from_center = abs(swing_target - SWING_CENTER)
    actual_length = base_length - COUPLING_RATIO * dist_from_center
    if label:
        print(f"  {label}")
    move_both(actual_length, swing_target)

def parse_and_bowl(text):
    t = text.lower()
    base_length = None
    length_name = None
    for key, val in LENGTH_PRESETS.items():
        if key in t:
            base_length = val
            length_name = key
            break
    if base_length is None:
        print("  Could not find a length (short / bouncer / good / full).")
        return False

    swing_target = SWING_CENTER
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
        if level is not None:
            swing_target = SWING_PRESETS[(direction, level)]
            swing_desc = f"{direction} {level}"

    dist_from_center = abs(swing_target - SWING_CENTER)
    actual_length = base_length - COUPLING_RATIO * dist_from_center
    print(f"  {length_name} ball, {swing_desc}")
    move_both(actual_length, swing_target)
    return True

def pick_length_type(probs):
    types = list(probs.keys())
    weights = list(probs.values())
    return random.choices(types, weights=weights, k=1)[0]

def pick_swing(max_level, no_swing_chance):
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
        stats["balls_played"] += 1
        if DELAY_BETWEEN_BALLS > 0 and ball < BALLS_PER_OVER:
            time.sleep(DELAY_BETWEEN_BALLS)
    print("=== Over complete ===\n")

def handle_scenario(t):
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

import contextlib

def listen_for_command_nonblocking():
    """
    Try a SHORT listen for a voice command. Returns recognized text, or
    None if nothing usable was heard. Designed to be called repeatedly
    inside the stance loop without blocking it for long.
    """
    try:
        with suppress_stderr():
            with sr.Microphone() as source:
                audio = rec.listen(source, timeout=0.3, phrase_time_limit=4)
    except sr.WaitTimeoutError:
        return None
    try:
        text = rec.recognize_google(audio, language=SPEECH_LANG)
        print(f"You said: {text}")
        return text
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        print(f"  Speech API error: {e}")
        return None

# =====================================================================
#  POSE / COACHING HELPERS  (from cricket_combined.py)
# =====================================================================
def get_pose(frame):
    results = model.predict(frame, imgsz=INFERENCE_SIZE,
                            conf=CONFIDENCE, verbose=False)
    if len(results) == 0 or results[0].keypoints is None:
        return None
    kxy = results[0].keypoints.xy
    kcf = results[0].keypoints.conf
    if kxy is None or kcf is None or kxy.shape[0] == 0 or kxy.shape[1] == 0:
        return None
    return kxy.cpu().numpy()[0], kcf.cpu().numpy()[0]

def torso_height(kpts):
    sh_mid = (kpts[L_SHOULDER] + kpts[R_SHOULDER]) / 2.0
    hip_mid = (kpts[L_HIP] + kpts[R_HIP]) / 2.0
    return np.linalg.norm(sh_mid - hip_mid)

def record_window():
    frames_data = []
    end = time.time() + WINDOW_SECONDS
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            continue
        pose = get_pose(frame)
        if pose is not None:
            frames_data.append(pose)
    return frames_data

def analyze_did_they_move(frames_data):
    if len(frames_data) < 2:
        print("  [move] not enough pose data to judge.")
        return
    torsos = [torso_height(k) for k, c in frames_data if torso_height(k) > 1]
    if not torsos:
        print("  [move] couldn't measure body size.")
        return
    avg_torso = np.mean(torsos)
    max_disp = 0.0
    for kp in TRACK_KP:
        xs = [k[kp][0] for k, c in frames_data if c[kp] >= CONFIDENCE]
        ys = [k[kp][1] for k, c in frames_data if c[kp] >= CONFIDENCE]
        if len(xs) < 2:
            continue
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        disp = (dx**2 + dy**2) ** 0.5
        max_disp = max(max_disp, disp)
    ratio = max_disp / avg_torso if avg_torso > 0 else 0
    moved = ratio >= MOVE_RATIO_THRESHOLD
    if moved:
        stats["move_good"] += 1
        speak("You are doing a good job moving your body towards the ball!")
    else:
        stats["move_bad"] += 1
        speak("Come on, try to move your body towards the ball")

def analyze_head_stillness(frames_data):
    if len(frames_data) < 2:
        print("  [head] not enough pose data to judge.")
        return
    torsos = [torso_height(k) for k, c in frames_data if torso_height(k) > 1]
    if not torsos:
        print("  [head] couldn't measure body size.")
        return
    avg_torso = np.mean(torsos)
    nose_pts = []
    body_pts = []
    for k, c in frames_data:
        if c[0] < CONFIDENCE:
            continue
        if min(c[L_SHOULDER], c[R_SHOULDER], c[L_HIP], c[R_HIP]) < CONFIDENCE:
            continue
        nose_pts.append(k[0])
        body_center = (k[L_SHOULDER] + k[R_SHOULDER] + k[L_HIP] + k[R_HIP]) / 4.0
        body_pts.append(body_center)
    if len(nose_pts) < 2:
        print("  [head] head/body not clearly visible enough.")
        return
    nose_pts = np.array(nose_pts)
    body_pts = np.array(body_pts)
    def travel(pts):
        dx = pts[:, 0].max() - pts[:, 0].min()
        dy = pts[:, 1].max() - pts[:, 1].min()
        return (dx**2 + dy**2) ** 0.5
    head_travel = travel(nose_pts)
    body_travel = travel(body_pts)
    extra = max(0.0, head_travel - body_travel)
    ratio = extra / avg_torso if avg_torso > 0 else 0
    if ratio < HEAD_STILL_MIN or ratio > HEAD_STILL_MAX:
        stats["head_bad"] += 1
        speak("Your head is falling while playing the shot! Keep your head steady!")
    else:
        stats["head_good"] += 1
        speak("You have a good, stable head position while hitting the ball!")

def run_shot_analysis():
    print(f"\n[BALL] beam broken. Waiting {START_DELAY}s then recording "
          f"{WINDOW_SECONDS}s...")
    time.sleep(START_DELAY)
    data = record_window()
    print(f"  captured {len(data)} pose frames. Analyzing...")
    analyze_did_they_move(data)
    analyze_head_stillness(data)

def body_tilt_angle(shoulder, hip):
    s = np.array(shoulder, dtype=float)
    h = np.array(hip, dtype=float)
    torso = h - s
    vertical = np.array([0.0, 1.0])
    dot = np.dot(torso, vertical)
    cross = torso[0] * vertical[1] - torso[1] * vertical[0]
    return abs(np.degrees(np.arctan2(cross, dot)))

def tilt_from_kpts(kpts, confs):
    left_conf = confs[L_SHOULDER] + confs[L_HIP]
    right_conf = confs[R_SHOULDER] + confs[R_HIP]
    if max(left_conf, right_conf) < (2 * CONFIDENCE):
        return None
    if left_conf >= right_conf:
        shoulder, hip = kpts[L_SHOULDER], kpts[L_HIP]
    else:
        shoulder, hip = kpts[R_SHOULDER], kpts[R_HIP]
    return body_tilt_angle(shoulder, hip)

def sideon_from_kpts(kpts, confs):
    needed = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if any(confs[i] < CONFIDENCE for i in needed):
        return None
    ls = kpts[L_SHOULDER]; rs = kpts[R_SHOULDER]
    lh = kpts[L_HIP];      rh = kpts[R_HIP]
    shoulder_dx = abs(ls[0] - rs[0])
    shoulder_mid = (ls + rs) / 2.0
    hip_mid = (lh + rh) / 2.0
    torso_h = np.linalg.norm(shoulder_mid - hip_mid)
    if torso_h < 1:
        return None
    return shoulder_dx / torso_h

# =====================================================================
#  MAIN LOOP
# =====================================================================
def post_voice_command_pause(seconds):
    """
    Wait quietly for `seconds` after a voice command finished moving the
    actuators, then stance monitoring can resume fresh. Keeps the camera
    buffer drained and swallows any beam re-triggers during the wait.
    """
    print(f"[PAUSE] {seconds:.0f}s pause after voice command...\n")
    end = time.time() + seconds
    while time.time() < end:
        cap.read()
        ball_event["broken"] = False
        time.sleep(0.02)

def main():
    tilt_history = deque(maxlen=WINDOW)
    sideon_history = deque(maxlen=WINDOW)
    last_check = 0.0
    started = False
    tilt_verdict_locked = False
    sideon_verdict_locked = False

    print("Ready. Waiting for the FIRST ball (beam break). Ctrl+C to stop.\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            # ---- A ball was physically bowled (break-beam) ----
            if ball_event["broken"]:
                ball_event["broken"] = False
                started = True
                stats["balls_played"] += 1

                run_shot_analysis()   # speaks feedback; blocks until done

                # 5s of silence AFTER the spoken feedback has finished playing.
                # Voice commands are ALSO listened for during this pause.
                print(f"[PAUSE] stance checks paused {PAUSE_AFTER_BALL:.0f}s\n")
                pause_end = time.time() + PAUSE_AFTER_BALL
                command_during_pause = False
                while time.time() < pause_end:
                    ball_event["broken"] = False

                    text = listen_for_command_nonblocking()
                    if text:
                        t = text.lower()

                        if END_SESSION_PHRASE in t:
                            print("[SESSION] end phrase heard - giving summary.\n")
                            speak_session_stats()
                            return   # triggers the try/finally cleanup below

                        handled_scenario = handle_scenario(t)
                        if handled_scenario:
                            cmd_ok = True
                        else:
                            cmd_ok = parse_and_bowl(text)

                        if cmd_ok:
                            command_during_pause = True
                            break   # command handled -> stop waiting out the
                                    # original 5s, we'll do the 3s post-command
                                    # pause instead right after this loop
                        else:
                            print("  [voice] command not understood - ignoring.\n")

                    cap.read()

                if command_during_pause:
                    post_voice_command_pause(POST_VOICE_COMMAND_PAUSE)

                tilt_history.clear()
                sideon_history.clear()
                tilt_verdict_locked = False
                sideon_verdict_locked = False
                last_check = time.time()
                if command_during_pause:
                    print("[RESTART] stance phase reset after voice command "
                          "(heard during pause)\n")
                else:
                    print("[RESUME] stance monitoring again\n")
                continue

            # ---- Nothing runs until the first ball has been bowled ----
            if not started:
                # still allow a voice command to kick things off if you want
                # to set up a delivery before the very first ball; comment
                # the next 3 lines out if you'd rather wait for a real ball.
                pass

            # ---- Listen for a voice command (non-blocking-ish, short try) ----
            text = listen_for_command_nonblocking()
            if text:
                t = text.lower()

                # ---- End-of-session phrase: speak stats and stop main loop ----
                if END_SESSION_PHRASE in t:
                    print("[SESSION] end phrase heard - giving summary.\n")
                    speak_session_stats()
                    break

                handled_scenario = handle_scenario(t)
                if handled_scenario:
                    command_handled = True
                else:
                    command_handled = parse_and_bowl(text)

                if not command_handled:
                    # Nothing recognized/understood -> do NOT reset stance,
                    # just go back to listening/checking as normal.
                    print("  [voice] command not understood - ignoring.\n")
                    continue

                # Command + servo movement finished -> 3s pause, then
                # reset stance phase fresh
                post_voice_command_pause(POST_VOICE_COMMAND_PAUSE)

                tilt_history.clear()
                sideon_history.clear()
                tilt_verdict_locked = False
                sideon_verdict_locked = False
                last_check = time.time()
                print("[RESTART] stance phase reset after voice command\n")
                continue

            if not started:
                continue

            # ---- Between-ball stance monitoring ----
            now = time.time()
            if now - last_check < CHECK_INTERVAL:
                continue
            last_check = now

            pose = get_pose(frame)
            if pose is None:
                continue
            kpts, confs = pose

            if not tilt_verdict_locked:
                tilt = tilt_from_kpts(kpts, confs)
                if tilt is not None:
                    is_tilting = tilt >= GOOD_TILT_LIMIT
                    tilt_history.append(is_tilting)
                    if len(tilt_history) == WINDOW:
                        tilt_count = sum(tilt_history)
                        good_count = WINDOW - tilt_count
                        if tilt_count >= TILT_COUNT_NEEDED:
                            stats["tilt_bad"] += 1
                            speak("Focus! Your body is tilting sideways in your stance!")
                            tilt_verdict_locked = True
                        elif good_count >= TILT_COUNT_NEEDED:
                            stats["tilt_good"] += 1
                            speak("Nice! Your body is stable in your stance!")
                            tilt_verdict_locked = True

            if not sideon_verdict_locked:
                sratio = sideon_from_kpts(kpts, confs)
                if sratio is not None:
                    is_open = sratio >= SIDEON_RATIO_LIMIT
                    sideon_history.append(is_open)
                    if len(sideon_history) == WINDOW:
                        open_count = sum(sideon_history)
                        square_count = WINDOW - open_count
                        if open_count >= SIDEON_COUNT_NEEDED:
                            stats["sideon_bad"] += 1
                            speak("Your shoulder is pointing towards mid-on! "
                                  "Try to point it towards the umpire!")
                            sideon_verdict_locked = True
                        elif square_count >= SIDEON_COUNT_NEEDED:
                            stats["sideon_good"] += 1
                            speak("Good job keeping your shoulder straight!")
                            sideon_verdict_locked = True

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        length_act.stop()
        swing_act.stop()
        spi.close()
        cap.release()

if __name__ == "__main__":
    main()
