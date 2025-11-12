from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional, Dict, Any
import base64
import numpy as np
import cv2
import time
import math
from collections import deque

# Heavy libs loaded lazily to improve startup
_mp_modules = None
_deepface = None


def _lazy_imports():
    global _mp_modules, _deepface
    if _mp_modules is None:
        import mediapipe as mp  # type: ignore
        _mp_modules = {
            "hands": mp.solutions.hands,
            "pose": mp.solutions.pose,
            "face": mp.solutions.face_mesh,
            "drawing": mp.solutions.drawing_utils,
        }
    if _deepface is None:
        from deepface import DeepFace  # type: ignore
        _deepface = DeepFace


class FrameRequest(BaseModel):
    imageBase64: str


app = FastAPI(title="ASIST ML Service", version="0.1.0")


def _euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _analyze_emotion(frame_bgr: np.ndarray) -> Optional[str]:
    try:
        _lazy_imports()
        result = _deepface.analyze(frame_bgr, actions=["emotion"], enforce_detection=False)
        if isinstance(result, list) and len(result) > 0 and "dominant_emotion" in result[0]:
            return result[0]["dominant_emotion"]
    except Exception:
        return None
    return None


# Global variables for hand movement tracking
_hand_movement_queue = deque(maxlen=5)
_prev_hand_y = None

def compute_hand_movement(landmarks):
    global _prev_hand_y
    y_positions = [lm.y for lm in landmarks.landmark]
    avg_y = np.mean(y_positions)
    if _prev_hand_y is None:
        _prev_hand_y = avg_y
        return 0.0
    movement = abs(avg_y - _prev_hand_y)
    _prev_hand_y = avg_y
    return movement

def analyze_frame(frame_bgr: np.ndarray) -> Dict[str, Any]:
    _lazy_imports()
    mp_hands = _mp_modules["hands"]
    mp_pose = _mp_modules["pose"]
    mp_face = _mp_modules["face"]
    mp_drawing = _mp_modules["drawing"]

    # Build processors on-demand; these are light per-call for single frame
    hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    face_mesh = mp_face.FaceMesh(refine_landmarks=True)

    emotion = _analyze_emotion(frame_bgr)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pose_result = pose.process(rgb)
    hands_result = hands.process(rgb)
    mesh_result = face_mesh.process(rgb)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    behavior = "neutral"

    # -------- GESTURE: COVERING EARS --------
    if hands_result.multi_hand_landmarks and len(faces) > 0:
        x, y, w, h = faces[0]
        left_ear = (x, y + h // 3)
        right_ear = (x + w, y + h // 3)
        for hand_landmarks in hands_result.multi_hand_landmarks:
            index_finger = hand_landmarks.landmark[8]
            hand_point = (int(index_finger.x * frame_bgr.shape[1]), int(index_finger.y * frame_bgr.shape[0]))
            dist_left = _euclidean_distance(hand_point, left_ear)
            dist_right = _euclidean_distance(hand_point, right_ear)
            if dist_left < 50 or dist_right < 50:
                behavior = "covering ears"

    # -------- GESTURE: SLOUCHING --------
    if pose_result.pose_landmarks and behavior == "neutral":
        lm = pose_result.pose_landmarks.landmark
        l_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
        vert_diff = abs(l_shoulder.y - l_hip.y)
        if vert_diff < 0.15:
            behavior = "slouching"

    # -------- GESTURE: GAZE AVERSION --------
    if mesh_result.multi_face_landmarks and behavior == "neutral":
        face_lm = mesh_result.multi_face_landmarks[0].landmark
        left_iris = face_lm[474]
        outer = face_lm[33]
        inner = face_lm[133]
        eye_width = abs(outer.x - inner.x)
        iris_offset = abs(left_iris.x - (outer.x + inner.x) / 2)
        if iris_offset > eye_width * 0.2:
            behavior = "gaze aversion"

    # -------- GESTURE: HAND FLAPPING --------
    if hands_result.multi_hand_landmarks and behavior == "neutral":
        for hand_landmarks in hands_result.multi_hand_landmarks:
            movement = compute_hand_movement(hand_landmarks)
            _hand_movement_queue.append(movement)
        avg_movement = np.mean(_hand_movement_queue)
        if avg_movement > 0.01:
            behavior = "hand flapping"

    # -------- INTENT INFERENCE --------
    intent = "calm"
    if emotion == "sad" and behavior in ["hand flapping", "covering ears"]:
        intent = "overwhelmed"
    elif emotion == "neutral" and behavior == "slouching":
        intent = "needs break"
    elif behavior == "gaze aversion":
        intent = "disengaged"
    elif behavior != "neutral":
        intent = "seeking regulation"

    return {
        "emotion": emotion or "none",
        "behavior": behavior,
        "intent": intent,
    }


@app.get("/health")
def health():
    return {"ok": True, "service": "ml-service"}


@app.post("/analyze/frame")
def analyze_frame_endpoint(req: FrameRequest):
    try:
        img_bytes = base64.b64decode(req.imageBase64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return {"error": "decode_failed"}
        t0 = time.time()
        result = analyze_frame(frame_bgr)
        result["latency_ms"] = int((time.time() - t0) * 1000)
        return result
    except Exception as e:
        return {"error": "analysis_failed", "detail": str(e)}


@app.post("/analyze/video_base64")
def analyze_video_base64(videoBase64: str, sampleMs: int = 300):
    try:
        video_bytes = base64.b64decode(videoBase64)
        npbuf = np.frombuffer(video_bytes, np.uint8)
        video = cv2.imdecode(npbuf, cv2.IMREAD_ANYCOLOR)
        # If imdecode fails, fallback to write temp file
        if video is None:
            tmp_path = "tmp_video.mp4"
            with open(tmp_path, "wb") as f:
                f.write(video_bytes)
            cap = cv2.VideoCapture(tmp_path)
        else:
            # imdecode won't yield a video capture; always use temp file path approach
            tmp_path = "tmp_video.mp4"
            with open(tmp_path, "wb") as f:
                f.write(video_bytes)
            cap = cv2.VideoCapture(tmp_path)

        if not cap.isOpened():
            return {"error": "video_decode_failed"}

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = total_frames / fps if fps > 0 else 0

        timeline = []
        t = 0.0
        step_frames = max(1, int((sampleMs / 1000.0) * fps))
        frame_index = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % step_frames == 0:
                t0 = time.time()
                result = analyze_frame(frame)
                result["timestamp"] = int(t * 1000)
                result["latency_ms"] = int((time.time() - t0) * 1000)
                timeline.append(result)
                t += sampleMs / 1000.0
            frame_index += 1

        cap.release()
        return {"timeline": timeline, "duration_s": duration_s}
    except Exception as e:
        return {"error": "video_analysis_failed", "detail": str(e)}


