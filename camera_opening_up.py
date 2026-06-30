# Stance "side-on vs open" calibration stream.
#
# Measures how square (side-on) the batsman is, using the horizontal spread
# between the two shoulders relative to torso height (so it's distance-
# independent). Shows the live number + a verdict in the browser stream so
# you can stand in different stances and learn your own threshold.
#
#   side-on (square)  -> shoulders stacked -> SMALL ratio
#   open / front-on   -> shoulders spread  -> LARGE ratio
#
# Run inside venv:
#   source ~/yolo_env/bin/activate
#   python3 stance_calibrate.py
# View: http://<PI_IP>:8000

import cv2
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO

CAMERA_INDEX   = 0
WIDTH, HEIGHT  = 1280, 720
MODEL_PATH     = "yolo11n-pose.pt"
CONFIDENCE     = 0.5
INFERENCE_SIZE = 480

# Default starting cutoff. Below = side-on, above = opening up.
# You'll tune this after watching the live number.
SIDEON_RATIO_LIMIT = 0.35

L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

app = Flask(__name__)
print("Loading YOLO pose model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass

def stance_ratio(kpts, confs):
    """
    Horizontal shoulder spread / torso height.
    Returns (ratio, shoulder_pts, hip_pts) or None if not measurable.
    """
    needed = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if any(confs[i] < CONFIDENCE for i in needed):
        return None

    ls = kpts[L_SHOULDER]; rs = kpts[R_SHOULDER]
    lh = kpts[L_HIP];      rh = kpts[R_HIP]

    shoulder_dx = abs(ls[0] - rs[0])              # horizontal spread (pixels)

    shoulder_mid = (ls + rs) / 2.0
    hip_mid = (lh + rh) / 2.0
    torso_h = np.linalg.norm(shoulder_mid - hip_mid)   # torso height (pixels)

    if torso_h < 1:
        return None

    ratio = shoulder_dx / torso_h
    return ratio, (ls, rs), (lh, rh)

def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        results = model.predict(frame, imgsz=INFERENCE_SIZE,
                                conf=CONFIDENCE, verbose=False)

        drew = False
        if len(results) > 0 and results[0].keypoints is not None:
            kxy = results[0].keypoints.xy
            kcf = results[0].keypoints.conf
            if kxy is not None and kcf is not None \
               and kxy.shape[0] > 0 and kxy.shape[1] > 0:
                frame = results[0].plot(img=frame, boxes=False)
                kpts = kxy.cpu().numpy()[0]
                confs = kcf.cpu().numpy()[0]

                res = stance_ratio(kpts, confs)
                if res is not None:
                    ratio, (ls, rs), (lh, rh) = res
                    side_on = ratio < SIDEON_RATIO_LIMIT
                    verdict = "SIDE-ON (square)" if side_on else "OPEN / not square"
                    color = (0, 255, 0) if side_on else (0, 0, 255)

                    cv2.putText(frame, f"Stance ratio: {ratio:.2f}",
                                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                color, 2, cv2.LINE_AA)
                    cv2.putText(frame, verdict, (20, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
                                cv2.LINE_AA)
                    cv2.putText(frame, f"(limit {SIDEON_RATIO_LIMIT:.2f})",
                                (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (200, 200, 200), 1, cv2.LINE_AA)

                    # draw shoulder line
                    cv2.line(frame, (int(ls[0]), int(ls[1])),
                             (int(rs[0]), int(rs[1])), color, 3)
                    drew = True

        if not drew:
            cv2.putText(frame, "Need both shoulders + hips visible",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2, cv2.LINE_AA)

        ok, buffer = cv2.imencode('.jpg', frame)
        if not ok:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return '<html><body style="margin:0;background:#000;">' \
           '<img src="/video" style="width:100%;height:auto;"></body></html>'

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Stance calibration stream. Open http://<PI_IP>:8000")
    print("Stand SIDE-ON and note the ratio; then OPEN UP and note it.")
    print("Pick a cutoff between the two and set SIDEON_RATIO_LIMIT.")
    app.run(host='0.0.0.0', port=8000, threaded=True)
