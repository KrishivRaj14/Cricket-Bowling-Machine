# Body-tilt monitor with break-beam gating.
# FIXED: reads camera continuously (fresh frames, good detection) and only
# evaluates the tilt LOGIC every CHECK_INTERVAL seconds.
#
# Run inside the venv:
#   source ~/yolo_env/bin/activate
#   python3 tilt_monitor.py

import time
from collections import deque

import cv2
import numpy as np
from gpiozero import Button
from ultralytics import YOLO

# ---- Tunable settings ----
CHECK_INTERVAL    = 0.5    # seconds between tilt LOGIC evaluations
WINDOW            = 6      # rolling window size (number of recent checks)
TILT_COUNT_NEEDED = 5      # how many of the last WINDOW must be tilting to fire
GOOD_TILT_LIMIT   = 8.0    # degrees from vertical considered upright
PAUSE_AFTER_BALL  = 6.0    # seconds to pause checking after beam break

# ---- Camera / model ----
CAMERA_INDEX   = 0
INFERENCE_SIZE = 480
CONFIDENCE     = 0.5
MODEL_PATH     = "yolo11n-pose.pt"

# ---- Break-beam ----
BEAM_PIN = 26

L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

print("Loading YOLO pose model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
# Keep the camera buffer tiny so we always get the freshest frame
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

def body_tilt_angle(shoulder, hip):
    s = np.array(shoulder, dtype=float)
    h = np.array(hip, dtype=float)
    torso = h - s
    vertical = np.array([0.0, 1.0])
    dot = np.dot(torso, vertical)
    cross = torso[0] * vertical[1] - torso[1] * vertical[0]
    return abs(np.degrees(np.arctan2(cross, dot)))

def tilt_from_frame(frame):
    """Return tilt magnitude in degrees, or None if no usable body."""
    results = model.predict(frame, imgsz=INFERENCE_SIZE,
                            conf=CONFIDENCE, verbose=False)
    if len(results) == 0 or results[0].keypoints is None:
        return None
    kxy = results[0].keypoints.xy
    kcf = results[0].keypoints.conf
    if kxy is None or kcf is None or kxy.shape[0] == 0 or kxy.shape[1] == 0:
        return None

    kpts = kxy.cpu().numpy()[0]
    confs = kcf.cpu().numpy()[0]

    left_conf = confs[L_SHOULDER] + confs[L_HIP]
    right_conf = confs[R_SHOULDER] + confs[R_HIP]
    if max(left_conf, right_conf) < (2 * CONFIDENCE):
        return None

    if left_conf >= right_conf:
        shoulder, hip = kpts[L_SHOULDER], kpts[L_HIP]
    else:
        shoulder, hip = kpts[R_SHOULDER], kpts[R_HIP]
    return body_tilt_angle(shoulder, hip)

def main():
    history = deque(maxlen=WINDOW)
    last_check = 0.0

    print("Monitoring body tilt. Ctrl+C to stop.\n")
    try:
        while True:
            # Always grab the freshest frame to keep detection good
            ok, frame = cap.read()
            if not ok:
                continue

            # Handle a ball detection -> hard pause for the full duration.
            if ball_event["broken"]:
                ball_event["broken"] = False
                print(f"\n[BALL] beam broken - pausing tilt checks "
                      f"{PAUSE_AFTER_BALL:.0f}s\n")

                # Hard, explicit pause: do nothing tilt-related for the full
                # duration. Keep draining the camera buffer so that when we
                # resume we get fresh frames, and clear any beam re-triggers
                # that happen during the pause.
                pause_end = time.time() + PAUSE_AFTER_BALL
                while time.time() < pause_end:
                    cap.read()                 # drain buffer, ignore result
                    ball_event["broken"] = False  # swallow re-triggers
                    time.sleep(0.02)

                history.clear()
                last_check = time.time()       # don't fire instantly on resume
                print("[RESUME] watching tilt again\n")
                continue

            now = time.time()

            # Only evaluate the LOGIC every CHECK_INTERVAL seconds
            if now - last_check < CHECK_INTERVAL:
                continue
            last_check = now

            tilt = tilt_from_frame(frame)
            if tilt is None:
                continue

            is_tilting = tilt >= GOOD_TILT_LIMIT
            history.append(is_tilting)

            if is_tilting:
                print(f"BD  ({tilt:.1f} deg)")

            # If enough of the recent window are tilting, fire and RESET.
            if len(history) == WINDOW and sum(history) >= TILT_COUNT_NEEDED:
                print(">>> BODY TILTING CONTINUOUSLY <<<")
                history.clear()    # reset so it must build up again from scratch

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()

if __name__ == "__main__":
    main()
