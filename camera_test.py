# Simple MJPEG camera stream you can view in any browser on the same network.
# Run on the Pi:   python3 camera_stream.py
# Then on your laptop/phone browser go to:   http://<PI_IP>:8000
#
# Find the Pi's IP with:  hostname -I   (use the first address)

import cv2
from flask import Flask, Response

# ---- Camera settings ----
CAMERA_INDEX = 0        # usually 0 for the first USB camera; try 1 if 0 fails
WIDTH = 1280            # start modest; raise to 1920 later if smooth
HEIGHT = 720
FPS = 30

app = Flask(__name__)

# Open the USB camera
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # MJPEG = needed for fps
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

if not cap.isOpened():
    print("ERROR: could not open camera. Try changing CAMERA_INDEX to 1.")

def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        # Encode the frame as JPEG
        ok, buffer = cv2.imencode('.jpg', frame)
        if not ok:
            continue
        frame_bytes = buffer.tobytes()
        # Yield it in the multipart MJPEG format browsers understand
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return '<html><body style="margin:0;background:#000;">' \
           '<img src="/video" style="width:100%;height:auto;"></body></html>'

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Stream starting...")
    print("On another device, open:  http://<YOUR_PI_IP>:8000")
    print("Find your Pi IP with:  hostname -I")
    app.run(host='0.0.0.0', port=8000, threaded=True)
