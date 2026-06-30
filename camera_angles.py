# Live camera stream with YOLO pose: measures BODY TILT for a side-on batsman.
#
# Body tilt = angle of the torso line (shoulder -> hip) away from vertical.
#   ~0 deg  = upright stance (good)
#   larger  = leaning/falling sideways
#
# Side-on aware: uses whichever side's shoulder+hip YOLO detects most
# confidently, instead of assuming both sides are visible.
#
# Run (inside venv):
#   source ~/yolo_env/bin/activate
#   python3 camera_angles.py
# View: http://<PI_IP>:8000   (hostname -I for the IP)

import cv2
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO

# ---- Camera ----
CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720
FPS = 30

# ---- Model ----
MODEL_PATH = "yolo11n-pose.pt"
CONFIDENCE = 0.5
INFERENCE_SIZE = 480

# ---- Body-tilt thresholds (tune these during calibration) ----
GOOD_TILT_LIMIT = 8.0   # degrees from vertical considered "good"

# COCO keypoint indices
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

app = Flask(__name__)

print("Loading YOLO pose model (first run downloads it)...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

if not cap.isOpened():
    print("ERROR: could not open camera. Try CAMERA_INDEX = 1.")

def body_tilt_angle(shoulder, hip):
    """
    Angle of the torso line (shoulder->hip) away from vertical, in degrees.
    0 = perfectly vertical (upright).
    Sign: + = leaning one way, - = leaning the other (we'll just show magnitude
    plus a direction word).
    Image y-axis points DOWN.
    """
    s = np.array(shoulder, dtype=float)
    h = np.array(hip, dtype=float)
    torso = h - s                      # vector pointing down the torso
    # Vertical reference pointing DOWN in image coords is (0, +1)
    vertical = np.array([0.0, 1.0])
    dot = np.dot(torso, vertical)
    cross = torso[0] * vertical[1] - torso[1] * vertical[0]
    angle = np.degrees(np.arctan2(cross, dot))
    return angle   # +/- degrees from vertical

def pick_best_side(kpts, confs):
    """
    Return (shoulder_xy, hip_xy, side_label) for whichever side has the
    highest combined shoulder+hip confidence. None if neither is usable.
    """
    left_conf = confs[L_SHOULDER] + confs[L_HIP]
    right_conf = confs[R_SHOULDER] + confs[R_HIP]

    if max(left_conf, right_conf) < (2 * CONFIDENCE):
        return None

    if left_conf >= right_conf:
        return kpts[L_SHOULDER], kpts[L_HIP], "L"
    else:
        return kpts[R_SHOULDER], kpts[R_HIP], "R"

def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        results = model.predict(frame, imgsz=INFERENCE_SIZE,
                                conf=CONFIDENCE, verbose=False)

        if len(results) > 0 and results[0].keypoints is not None \
           and results[0].keypoints.xy.shape[1] > 0 \
           and results[0].keypoints.xy.shape[0] > 0:
            r = results[0]
            frame = r.plot(img=frame, boxes=False)

            kpts_all = r.keypoints.xy.cpu().numpy()     # (people, 17, 2)
            confs_all = r.keypoints.conf.cpu().numpy()   # (people, 17)

            # Guard: make sure at least one person actually came back
            if kpts_all.shape[0] == 0 or confs_all is None:
                cv2.putText(frame, "No person detected", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
                            cv2.LINE_AA)
                ok, buffer = cv2.imencode('.jpg', frame)
                if ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n'
                           + buffer.tobytes() + b'\r\n')
                continue

            # Use the first detected person
            kpts = kpts_all[0]
            confs = confs_all[0]

            picked = pick_best_side(kpts, confs)

            if picked is not None:
                shoulder, hip, side = picked
                angle = body_tilt_angle(shoulder, hip)
                mag = abs(angle)
                direction = "" if mag < 1 else (
                    "leaning" )

                good = mag < GOOD_TILT_LIMIT
                color = (0, 255, 0) if good else (0, 0, 255)
                status = "UPRIGHT" if good else "TILTING"

                text = f"Body tilt: {mag:.1f} deg  {status}  (side {side})"
                cv2.putText(frame, text, (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

                # Draw the torso line we measured
                s_pt = (int(shoulder[0]), int(shoulder[1]))
                h_pt = (int(hip[0]), int(hip[1]))
                cv2.line(frame, s_pt, h_pt, color, 3)
            else:
                cv2.putText(frame, "Torso not clearly visible", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
                            cv2.LINE_AA)
        else:
            cv2.putText(frame, "No person detected", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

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
    print("Body-tilt stream starting...")
    print("Open http://<YOUR_PI_IP>:8000  (hostname -I for the IP)")
    app.run(host='0.0.0.0', port=8000, threaded=True)
