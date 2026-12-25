import os, time, threading, logging
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from pupil_apriltags import Detector

from race import RaceCore

CAMERA_INDEX = 1
FRAME_W, FRAME_H = 640, 480
DETECT_EVERY = 1
QUAD_DECIMATE = 2.5
LAP_TOTAL = 3
COUNTDOWN_SEC = 5
LINE_ORIENT = 'v'
PHOTO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'photos')
os.makedirs(PHOTO_DIR, exist_ok=True)

app = Flask(__name__, static_folder='static', static_url_path='')
logging.basicConfig(level=logging.INFO)
log = logging.getLogger('laptimer')

race = RaceCore(line_orient=LINE_ORIENT, laps_total=LAP_TOTAL)
detector = Detector(families='tag36h11', nthreads=4,
                    quad_decimate=QUAD_DECIMATE, quad_sigma=0.8,
                    refine_edges=True, decode_sharpening=0.25)

frame_lock = threading.Lock()
latest_frame = None
overlay_frame = None
latest_dets = []
running = True
fps_counter = {'n': 0, 't': time.time(), 'fps': 0.0}

ORANGE = (0, 165, 255)


def camera_loop():
    global latest_frame, running
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Не удалось открыть камеру %s", CAMERA_INDEX)
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    log.info("Камера открыта: %sx%s", int(cap.get(3)), int(cap.get(4)))
    while running:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue
        with frame_lock:
            latest_frame = frame
    cap.release()


def detect_loop():
    global overlay_frame, latest_dets
    n = 0
    while running:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.005)
            continue
        n += 1
        if n % DETECT_EVERY == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dets = detector.detect(gray)
            latest_dets = [{'id': d.tag_id, 'center': (d.center[0], d.center[1])}
                           for d in dets]
            now = time.time()
            if race.countdown_end is not None and now >= race.countdown_end:
                race.countdown_end = None
                race.start()
                log.info("АВТОСТАРТ!")
            race.update(latest_dets, frame.shape, now, frame=frame,
                        photo_cb=save_photo)
        vis = frame.copy()
        H, W = vis.shape[:2]
        line = W // 2 if race.line_orient == 'v' else H // 2
        if race.line_orient == 'v':
            cv2.line(vis, (line, 0), (line, H), ORANGE, 2)
        else:
            cv2.line(vis, (0, line), (W, line), ORANGE, 2)
        for d in latest_dets:
            cx, cy = map(int, d['center'])
            cv2.circle(vis, (cx, cy), 6, (255, 255, 255), 2)
            st = race.tags.get(d['id'])
            label = f"#{d['id']}"
            if st:
                label += f" K:{len(st.laps)}/{race.laps_total}"
                if st.laps:
                    label += f" {st.laps[-1][1]:.2f}s"
                if st.finished:
                    label += f" FINISH P{st.position}"
            cv2.putText(vis, label, (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, ORANGE, 2)
        # FPS
        c = fps_counter
        c['n'] += 1
        if time.time() - c['t'] >= 1.0:
            c['fps'] = c['n'] / (time.time() - c['t'])
            c['n'], c['t'] = 0, time.time()
        cv2.putText(vis, f"FPS {c['fps']:.0f}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if race.running:
            cv2.putText(vis, "REC", (W - 60, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        if race.countdown_end is not None:
            left = race.countdown_end - time.time()
            num = str(int(left) + 1) if left > 0 else "GO!"
            cv2.putText(vis, num, (W // 2 - 60, H // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, ORANGE, 8)
        overlay_frame = vis
        time.sleep(0.001)


def save_photo(tag_id, lap_no, frame):
    name = f"tag{tag_id:02d}_lap{lap_no:02d}_{int(time.time()*1000)}.jpg"
    path = os.path.join(PHOTO_DIR, name)
    cv2.imwrite(path, frame)
    return name


def mjpeg():
    while True:
        if overlay_frame is not None:
            ok, buf = cv2.imencode('.jpg', overlay_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                       + buf.tobytes() + b'\r\n')
        time.sleep(0.001)


@app.route('/')
def index():
    return app.send_static_file('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/state')
def state():
    s = race.stats()
    s['fps'] = round(fps_counter['fps'], 1)
    s['detections'] = len(latest_dets)
    if race.countdown_end is not None:
        s['countdown'] = max(0.0, round(race.countdown_end - time.time(), 2))
    else:
        s['countdown'] = None
    return jsonify(s)


@app.route('/api/start', methods=['POST'])
def start():
    race.countdown_end = None
    race.start()
    return jsonify(ok=True, running=True)


@app.route('/api/start_countdown', methods=['POST'])
def start_countdown():
    race.stop()
    race.countdown_end = time.time() + COUNTDOWN_SEC
    return jsonify(ok=True, countdown=COUNTDOWN_SEC)


@app.route('/api/stop', methods=['POST'])
def stop():
    race.stop()
    return jsonify(ok=True, running=False)


@app.route('/api/reset', methods=['POST'])
def reset():
    race.reset()
    return jsonify(ok=True)


@app.route('/api/config', methods=['POST'])
def config():
    data = request.get_json(force=True) or {}
    if 'laps_total' in data:
        race.laps_total = max(1, int(data['laps_total']))
    if 'line_orient' in data and data['line_orient'] in ('h', 'v'):
        race.line_orient = data['line_orient']
    if 'hyst' in data:
        race.hyst = max(5, int(data['hyst']))
    if 'min_lap' in data:
        race.min_lap = max(0.1, float(data['min_lap']))
    return jsonify(ok=True)


@app.route('/api/photo/<name>')
def photo(name):
    return send_from_directory(PHOTO_DIR, name)


if __name__ == '__main__':
    t_cam = threading.Thread(target=camera_loop, daemon=True)
    t_det = threading.Thread(target=detect_loop, daemon=True)
    t_cam.start(); t_det.start()
    log.info("Сервер: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
