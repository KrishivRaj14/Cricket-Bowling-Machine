# Live camera stream with YOLO pose overlay: skeleton + labeled joints
# with pixel coordinates, viewable in a browser.
#
# Run on the Pi (inside the yolo_env venv):
#   source ~/yolo_env/bin/activate
#   python3 camera_yolo_pose_stream.py
#
# View on another device's browser:  http://<PI_IP>:8000
# Find Pi IP with:  hostname -I

import cv2
from flask import Flask, Response
from ultralytics import YOLO

# ---- Camera settings ----
CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720
FPS = 30

# ---- Model settings ----
# First run downloads the model automatically (needs internet once).
# "n" = nano, smallest/fastest, best for Pi.
MODEL_PATH = "yolo11n-pose.pt"
CONFIDENCE = 0.5          # minimum confidence to draw a detection
INFERENCE_SIZE = 480      # smaller = faster on Pi; try 640 if Pi keeps up

# YOLO pose keypoint index -> human-readable name (COCO 17-keypoint format)
KEYPOINT_NAMES = {
    0: "NOSE",
    5: "LEFT_SHOULDER",  6: "RIGHT_SHOULDER",
    7: "LEFT_ELBOW",     8: "RIGHT_ELBOW",
    9: "LEFT_WRIST",     10: "RIGHT_WRIST",
    11: "LEFT_HIP",      12: "RIGHT_HIP",
    13: "LEFT_KNEE",     14: "RIGHT_KNEE",
    15: "LEFT_ANKLE",    16: "RIGHT_ANKLE",
}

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

def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        results = model.predict(
            frame, imgsz=INFERENCE_SIZE, conf=CONFIDENCE, verbose=False
        )

        if len(results) > 0 and results[0].keypoints is not None:
            r = results[0]
            # Draw YOLO's own skeleton lines + dots first
            frame = r.plot(img=frame, boxes=False)

            # Then add our own name + coordinate labels on top
            kpts = r.keypoints.xy.cpu().numpy()      # shape: (people, 17, 2)
            confs = r.keypoints.conf.cpu().numpy()    # shape: (people, 17)

            for person_idx in range(kpts.shape[0]):
                for kp_idx, name in KEYPOINT_NAMES.items():
                    x, y = kpts[person_idx, kp_idx]
                    c = confs[person_idx, kp_idx]
                    if c < CONFIDENCE or (x == 0 and y == 0):
                        continue
                    px, py = int(x), int(y)
                    label = f"{name} ({px},{py})"
                    cv2.putText(frame, label, (px + 6, py - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                                cv2.LINE_AA)
        else:
            cv2.putText(frame, "No person detected", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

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
    print("Pose stream starting...")
    print("On another device, open:  http://<YOUR_PI_IP>:8000")
    print("Find your Pi IP with:  hostname -I")
    app.run(host='0.0.0.0', port=8000, threaded=True)
