import time
from collections import deque
import numpy as np
import cv2
from gpiozero import Button
from ultralytics import YOLO

# =====================================================================
#  TUNABLE SETTINGS  (kept identical to your separate files)
# =====================================================================

# ---- Shot window (during-shot) ----
START_DELAY    = 0.4    # seconds to wait after beam before recording (ball travel)
WINDOW_SECONDS = 1.5    # how long to record the shot

# ---- "Did they move" check ----
MOVE_RATIO_THRESHOLD = 0.08

# ---- "Head stillness" check ----
HEAD_STILL_MIN = 0.17
HEAD_STILL_MAX = 0.6

# ---- Body-tilt (stance, between balls) ----
CHECK_INTERVAL    = 0.5    # seconds between stance LOGIC evaluations
WINDOW            = 6      # rolling window size (recent checks)
TILT_COUNT_NEEDED = 5      # how many of last WINDOW tilting to fire
GOOD_TILT_LIMIT   = 8.0    # degrees from vertical considered upright
PAUSE_AFTER_BALL  = 6.0    # seconds to pause stance checks after beam break

# ---- Side-on stance (between balls) ----
SIDEON_RATIO_LIMIT = 0.35  # below = side-on, above = opening up

# ---- Camera / model ----
CAMERA_INDEX   = 0
INFERENCE_SIZE = 480
CONFIDENCE     = 0.5
MODEL_PATH     = "yolo11n-pose.pt"

# ---- Break-beam ----
BEAM_PIN = 26

# COCO keypoints
TRACK_KP = [0, 5, 6, 9, 10, 11, 12]   # nose, shoulders, wrists, hips
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

# =====================================================================
#  SETUP
# =====================================================================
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
#  SHARED POSE HELPERS
# =====================================================================
def get_pose(frame):
    """Return (kpts, confs) for first person, or None."""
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

# =====================================================================
#  DURING-SHOT ANALYSIS
# =====================================================================
def record_window():
    """Capture poses for WINDOW_SECONDS. Returns list of (kpts, confs)."""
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
        print(f"  [move] MOVED into the shot (ratio {ratio:.2f}) - good trigger.")
    else:
        print(f"  [move] NO real movement (ratio {ratio:.2f}) - froze / didn't trigger.")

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
    if ratio < HEAD_STILL_MIN:
        print(f"  [head] HEAD UNSTABLE (extra {ratio:.2f}) - too little head movement, take head to ball")
    elif ratio > HEAD_STILL_MAX:
        print(f"  [head] HEAD UNSTABLE (extra {ratio:.2f}) - too much head movement, head falling over")
    else:
        print(f"  [head] HEAD STABLE (extra {ratio:.2f}) -  stable head")

def run_shot_analysis():
    print(f"\n[BALL] beam broken. Waiting {START_DELAY}s then recording "
          f"{WINDOW_SECONDS}s...")
    time.sleep(START_DELAY)
    data = record_window()
    print(f"  captured {len(data)} pose frames. Analyzing...")
    analyze_did_they_move(data)
    analyze_head_stillness(data)

# =====================================================================
#  BETWEEN-BALL STANCE ANALYSIS  (body tilt + side-on)
# =====================================================================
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
def main():
    tilt_history = deque(maxlen=WINDOW)
    sideon_history = deque(maxlen=WINDOW)
    last_check = 0.0
    started = False   # stance monitoring only begins after the first ball

    print("Ready. Waiting for the FIRST ball (beam break). Ctrl+C to stop.\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            # ---- A ball was bowled ----
            if ball_event["broken"]:
                ball_event["broken"] = False
                started = True

                # During-shot analysis first
                run_shot_analysis()

                # Then the 6s pause before stance resumes
                print(f"[PAUSE] stance checks paused {PAUSE_AFTER_BALL:.0f}s\n")
                pause_end = time.time() + PAUSE_AFTER_BALL
                while time.time() < pause_end:
                    cap.read()                    # keep frames fresh
                    ball_event["broken"] = False  # swallow re-triggers
                    time.sleep(0.02)

                tilt_history.clear()
                sideon_history.clear()
                last_check = time.time()
                print("[RESUME] stance monitoring again\n")
                continue

            # ---- Nothing runs until the first ball has been bowled ----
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

            # Body tilt: only announce CONTINUOUSLY at 5-of-6, then reset
            tilt = tilt_from_kpts(kpts, confs)
            if tilt is not None:
                is_tilting = tilt >= GOOD_TILT_LIMIT
                tilt_history.append(is_tilting)
                if len(tilt_history) == WINDOW and sum(tilt_history) >= TILT_COUNT_NEEDED:
                    print(">>> BODY TILTING CONTINUOUSLY <<<")
                    tilt_history.clear()

            # Side-on stance: only announce OPENING UP at 5-of-6, then reset
            sratio = sideon_from_kpts(kpts, confs)
            if sratio is not None:
                is_open = sratio >= SIDEON_RATIO_LIMIT
                sideon_history.append(is_open)
                if len(sideon_history) == WINDOW and sum(sideon_history) >= TILT_COUNT_NEEDED:
                    print(">>> OPENING UP / NOT SIDE-ON <<<")
                    sideon_history.clear()

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()

if __name__ == "__main__":
    main()
