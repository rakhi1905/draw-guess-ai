"""
Draw & Guess AI - Flask Backend
Webcam hand tracking with MediaPipe + Claude AI guessing
"""

import cv2
import mediapipe as mp
import numpy as np
import base64
import json
import io
import time
from flask import Flask, render_template, Response, request, jsonify
from PIL import Image, ImageFilter
import threading

app = Flask(__name__)

# ─── MediaPipe Setup ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ─── Global State ──────────────────────────────────────────────────────────────
class DrawingState:
    def __init__(self):
        self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        self.prev_x = None
        self.prev_y = None
        self.drawing = False
        self.brush_color = (255, 255, 255)
        self.brush_size = 8
        self.lock = threading.Lock()
        self.is_pinching = False
        self.finger_pos = None
        self.stroke_count = 0
        self.last_guess_time = 0
        self.timer_start = None
        self.timer_active = False
        self.score = 0
        self.current_challenge = None

state = DrawingState()

# ─── Camera ────────────────────────────────────────────────────────────────────
camera = None
camera_lock = threading.Lock()

def get_camera():
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
    return camera

# ─── Hand Landmark Indices ─────────────────────────────────────────────────────
INDEX_TIP = 8
INDEX_MCP = 5
MIDDLE_TIP = 12
THUMB_TIP = 4
THUMB_IP = 3

def is_finger_extended(landmarks, tip_idx, mcp_idx):
    return landmarks[tip_idx].y < landmarks[mcp_idx].y

def get_pinch_distance(landmarks, tip1, tip2):
    p1 = landmarks[tip1]
    p2 = landmarks[tip2]
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def process_frame(frame, hands_detector):
    """Process a single frame: detect hand, draw on canvas."""
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb)

    overlay = frame.copy()
    finger_up = False
    curr_x, curr_y = None, None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # Index finger tip position
            ix = int(lm[INDEX_TIP].x * w)
            iy = int(lm[INDEX_TIP].y * h)
            curr_x, curr_y = ix, iy
            state.finger_pos = (ix, iy)

            # Check if index finger is raised (drawing mode)
            index_up = lm[INDEX_TIP].y < lm[INDEX_MCP].y
            middle_up = lm[MIDDLE_TIP].y < lm[5].y

            # Pinch = index + thumb close = STOP drawing (lift pen)
            pinch_dist = get_pinch_distance(lm, INDEX_TIP, THUMB_TIP)
            is_pinching = pinch_dist < 0.05

            if index_up and not middle_up and not is_pinching:
                finger_up = True

            # Visual: draw landmarks
            mp_draw.draw_landmarks(
                overlay, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(255, 182, 193), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(173, 216, 230), thickness=2)
            )

            # Finger cursor circle
            color = (100, 200, 255) if finger_up else (180, 180, 180)
            cv2.circle(overlay, (ix, iy), state.brush_size + 4, color, 2)
            cv2.circle(overlay, (ix, iy), 3, (255, 255, 255), -1)

    # ─── Draw on canvas ──────────────────────────────────────────────────────
    with state.lock:
        if finger_up and curr_x is not None:
            if state.prev_x is not None and state.prev_y is not None:
                cv2.line(state.canvas,
                         (state.prev_x, state.prev_y),
                         (curr_x, curr_y),
                         state.brush_color,
                         state.brush_size * 2)
                state.stroke_count += 1
            state.prev_x, state.prev_y = curr_x, curr_y
            state.drawing = True
        else:
            state.prev_x = None
            state.prev_y = None

    # ─── Blend canvas onto frame ──────────────────────────────────────────────
    with state.lock:
        canvas_copy = state.canvas.copy()

    canvas_mask = cv2.cvtColor(canvas_copy, cv2.COLOR_BGR2GRAY)
    _, canvas_mask = cv2.threshold(canvas_mask, 10, 255, cv2.THRESH_BINARY)
    canvas_mask_3ch = cv2.cvtColor(canvas_mask, cv2.COLOR_GRAY2BGR)

    colored_canvas = canvas_copy.copy()
    colored_canvas[canvas_copy > 0] = canvas_copy[canvas_copy > 0]

    alpha = 0.7
    composite = cv2.addWeighted(overlay, 1.0, colored_canvas, 0.9, 0)

    # Timer overlay
    if state.timer_active and state.timer_start:
        elapsed = time.time() - state.timer_start
        remaining = max(0, 30 - int(elapsed))
        color_t = (0, 255, 0) if remaining > 10 else (0, 165, 255) if remaining > 5 else (0, 0, 255)
        cv2.putText(composite, f"⏱ {remaining}s", (10, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, color_t, 2)
        if remaining == 0:
            state.timer_active = False

    # Drawing status indicator
    status = "✏️ DRAWING" if finger_up else "✋ HOVER"
    status_color = (100, 255, 150) if finger_up else (200, 200, 200)
    cv2.putText(composite, status, (w - 180, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    return composite


def generate_frames():
    """Generator for MJPEG stream."""
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    )
    cam = get_camera()

    while True:
        success, frame = cam.read()
        if not success:
            # Send blank frame
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera not found", (160, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
            time.sleep(0.1)
            continue

        processed = process_frame(frame, hands)
        _, buffer = cv2.imencode('.jpg', processed, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_canvas')
def get_canvas():
    """Return current canvas as base64 PNG for display/analysis."""
    with state.lock:
        canvas_copy = state.canvas.copy()
    _, buffer = cv2.imencode('.png', canvas_copy)
    b64 = base64.b64encode(buffer).decode('utf-8')
    return jsonify({
        'canvas': b64,
        'stroke_count': state.stroke_count,
        'has_drawing': state.stroke_count > 0
    })

@app.route('/clear_canvas', methods=['POST'])
def clear_canvas():
    with state.lock:
        state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        state.prev_x = None
        state.prev_y = None
        state.stroke_count = 0
        state.drawing = False
    return jsonify({'status': 'cleared'})

@app.route('/get_drawing_for_ai')
def get_drawing_for_ai():
    """
    Return a clean, processed version of the drawing canvas
    optimized for AI analysis: white background, black strokes, cropped.
    """
    with state.lock:
        canvas_copy = state.canvas.copy()

    # Convert to grayscale
    gray = cv2.cvtColor(canvas_copy, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # White background, black drawing
    white_bg = np.ones((480, 640), dtype=np.uint8) * 255
    white_bg[mask > 0] = 0

    # Auto-crop around drawing with padding
    coords = cv2.findNonZero(mask)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 30
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(640, x + w + pad)
        y2 = min(480, y + h + pad)
        cropped = white_bg[y1:y2, x1:x2]

        # Make square
        size = max(cropped.shape[:2])
        sq = np.ones((size, size), dtype=np.uint8) * 255
        oh = (size - cropped.shape[0]) // 2
        ow = (size - cropped.shape[1]) // 2
        sq[oh:oh+cropped.shape[0], ow:ow+cropped.shape[1]] = cropped

        # Resize to 224x224
        final = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA)
    else:
        final = white_bg

    # Convert to PIL for additional processing
    pil_img = Image.fromarray(final)
    pil_img = pil_img.filter(ImageFilter.SMOOTH)

    buffer = io.BytesIO()
    pil_img.save(buffer, format='PNG')
    b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    return jsonify({
        'image': b64,
        'has_drawing': coords is not None,
        'stroke_count': state.stroke_count
    })

@app.route('/set_brush', methods=['POST'])
def set_brush():
    data = request.json
    if 'size' in data:
        state.brush_size = max(2, min(20, int(data['size'])))
    if 'color' in data:
        # color as [R, G, B]
        c = data['color']
        state.brush_color = (c[2], c[1], c[0])  # BGR
    return jsonify({'status': 'ok', 'size': state.brush_size})

@app.route('/start_timer', methods=['POST'])
def start_timer():
    state.timer_start = time.time()
    state.timer_active = True
    data = request.json or {}
    state.current_challenge = data.get('word', None)
    return jsonify({'status': 'started', 'challenge': state.current_challenge})

@app.route('/stop_timer', methods=['POST'])
def stop_timer():
    state.timer_active = False
    return jsonify({'status': 'stopped'})

@app.route('/add_score', methods=['POST'])
def add_score():
    data = request.json or {}
    pts = data.get('points', 10)
    state.score += pts
    return jsonify({'score': state.score})

@app.route('/get_score')
def get_score():
    return jsonify({'score': state.score, 'timer_active': state.timer_active})

@app.route('/reset_score', methods=['POST'])
def reset_score():
    state.score = 0
    return jsonify({'score': 0})

if __name__ == '__main__':
    print("\n🎨 Draw & Guess AI is starting...")
    print("📷 Make sure your webcam is connected")
    print("🌐 Open: http://localhost:5000\n")
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
