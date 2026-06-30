# Shot analysis window + first check: "did the batsman move at all?"
#
# Flow:
#   - Wait for the break-beam to fire (ball passes).
#   - Wait START_DELAY seconds (ball travel time to batsman) - tunable.
#   - Record poses for WINDOW_SECONDS (the shot).
#   - After recording, analyze: did the batsman actually move/trigger?
#
# This is the reusable "window" plumbing. More checks plug in later.
#
# Run inside venv:
#   source ~/yolo_env/bin/activate
#   python3 shot_window.py

import time
import numpy as np
import cv2
from gpiozero import Button
from ultralytics import YOLO

# ---- Tunable window settings ----
START_DELAY    = 0.4    # seconds to wait after beam before recording (ball travel)
WINDOW_SECONDS = 1.5    # how long to record the shot

# ---- "Did they move" check ----
# Movement is measured as how far keypoints shift (pixels) relative to body
# size, across the recorded window. Below this = "no real movement".
MOVE_RATIO_THRESHOLD = 0.55   # tune: fraction of torso height of total movement

# ---- Camera / model ----
CAMERA_INDEX   = 0
INFERENCE_SIZE = 480
CONFIDENCE     = 0.5
MODEL_PATH     = "yolo11n-pose.pt"

# ---- Break-beam ----
BEAM_PIN = 26

# COCO keypoints we track for movement (upper/body, reliable ones)
TRACK_KP = [0, 5, 6, 9, 10, 11, 12]   # nose, shoulders, wrists, hips
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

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

beam = Button(BEAM_PIN, pull_up=True)
ball_event = {"broken": False}
def on_beam_break():
    ball_event["broken"] = True
beam.when_pressed = on_beam_break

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
    """Did the batsman actually move during the window?"""
    if len(frames_data) < 2:
        print("  [move] not enough pose data to judge.")
        return

    # For each tracked keypoint, measure how far it ranged across the window,
    # normalized by average torso height (so it's distance-independent).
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

def main():
    print("Ready. Waiting for ball (beam break). Ctrl+C to stop.\n")
    try:
        while True:
            # keep draining the buffer while idle so frames stay fresh
            cap.read()

            if ball_event["broken"]:
                ball_event["broken"] = False
                print(f"\n[BALL] beam broken. Waiting {START_DELAY}s then recording "
                      f"{WINDOW_SECONDS}s...")
                time.sleep(START_DELAY)
                data = record_window()
                print(f"  captured {len(data)} pose frames. Analyzing...")
                analyze_did_they_move(data)
                # swallow any beam re-triggers that happened mid-shot
                ball_event["broken"] = False
                print("[READY] waiting for next ball.\n")

            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()

if __name__ == "__main__":
    main()
