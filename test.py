# random not working code, just for reference of emotional detection 
from tensorflow.keras.models import load_model
asd_model = load_model("asd_td_final.h5") 
import cv2
import math
import time
import pandas as pd
import numpy as np
from collections import deque
from deepface import DeepFace
from google.protobuf import message_factory as _message_factory
from google.protobuf import symbol_database as _symbol_database

if not hasattr(_symbol_database.SymbolDatabase, "GetPrototype"):
    def _get_prototype(self, descriptor):  # type: ignore[override]
        return _message_factory.GetMessageClass(descriptor)

    _symbol_database.SymbolDatabase.GetPrototype = _get_prototype  # type: ignore[attr-defined]

import mediapipe as mp
import uuid

def predict_asd_prob(face_img):
    """Predict ASD vs TD probability from a cropped face."""
    import cv2, numpy as np
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = cv2.resize(face_img, (224, 224))
    face_img = face_img.astype("float32") / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    prob = asd_model.predict(face_img)[0]  # shape (2,) or (1,) depending on model
    # if categorical: prob[0]=ASD prob, prob[1]=TD prob
    return float(prob[0])  


# Setup
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_face = mp.solutions.face_mesh

hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

log = []
session_id = str(uuid.uuid4())
recording_id = "recording_0"
subject_id = "subject_0"
prev_hand_y = None
hand_movement_queue = deque(maxlen=5)
frame_index = 0

def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def analyze_emotion(frame):
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        if isinstance(result, list) and result:
            item = result[0]
        else:
            item = result
        if item and 'dominant_emotion' in item:
            return item
    except:
        return None

def compute_hand_movement(landmarks):
    global prev_hand_y
    y_positions = [lm.y for lm in landmarks.landmark]
    avg_y = np.mean(y_positions)
    if prev_hand_y is None:
        prev_hand_y = avg_y
        return 0.0
    movement = abs(avg_y - prev_hand_y)
    prev_hand_y = avg_y
    return movement

# Run loop
cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

start_time = time.time()
last_logged = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    emotion_result = analyze_emotion(frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pose_result = pose.process(rgb)
    hands_result = hands.process(rgb)
    mesh_result = face_mesh.process(rgb)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, 1.1, 4)
    behavior = "neutral"
    face_detected = False
    face_confidence = 0.0
    # Defaults for expression probabilities
    expr_neutral = 0.0
    expr_happy = 0.0
    expr_sad = 0.0
    expr_angry = 0.0
    expr_surprise = 0.0
    face_model_pred_label = "none"

    if len(faces) > 0:
        x,y,w,h = faces[0]
        face_crop = frame[y:y+h, x:x+w]
        asd_prob = predict_asd_prob(face_crop)
        cv2.putText(frame, f"ASD Prob: {asd_prob:.2f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        face_detected = True
    else:
        asd_prob = 0.0


    # Pull emotion details if available
    if emotion_result:
        # dominant label
        if 'dominant_emotion' in emotion_result:
            face_model_pred_label = str(emotion_result['dominant_emotion'])
        # expression scores (DeepFace typically returns percentages)
        emotions = emotion_result.get('emotion', {}) or {}
        scale = 100.0 if (emotions and max(emotions.values()) > 1.0) else 1.0
        expr_neutral = float(emotions.get('neutral', 0.0)) / scale
        expr_happy = float(emotions.get('happy', 0.0)) / scale
        expr_sad = float(emotions.get('sad', 0.0)) / scale
        expr_angry = float(emotions.get('angry', 0.0)) / scale
        expr_surprise = float(emotions.get('surprise', 0.0)) / scale
        # confidence proxy: max probability among provided emotions
        if emotions:
            max_val = max(float(v) for v in emotions.values())
            face_confidence = max_val / (100.0 if max_val > 1.0 else 1.0)
    # -------- GESTURE: COVERING EARS --------
    if hands_result.multi_hand_landmarks and len(faces) > 0:
        x, y, w, h = faces[0]
        left_ear = (x, y + h // 3)
        right_ear = (x + w, y + h // 3)

        for hand_landmarks in hands_result.multi_hand_landmarks:
            index_finger = hand_landmarks.landmark[8]
            hand_point = (int(index_finger.x * frame.shape[1]), int(index_finger.y * frame.shape[0]))
            dist_left = euclidean_distance(hand_point, left_ear)
            dist_right = euclidean_distance(hand_point, right_ear)
            if dist_left < 50 or dist_right < 50:
                behavior = "covering ears"

    # -------- GESTURE: SLOUCHING --------
    if pose_result.pose_landmarks:
        lm = pose_result.pose_landmarks.landmark
        l_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        l_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
        vert_diff = abs(l_shoulder.y - l_hip.y)
        if vert_diff < 0.15 and behavior == "neutral":
            behavior = "slouching"

    # -------- GESTURE: GAZE AVERSION --------
    if mesh_result.multi_face_landmarks:
        face_lm = mesh_result.multi_face_landmarks[0].landmark
        left_iris = face_lm[474]
        outer = face_lm[33]
        inner = face_lm[133]
        eye_width = abs(outer.x - inner.x)
        iris_offset = abs(left_iris.x - (outer.x + inner.x) / 2)
        if iris_offset > eye_width * 0.2 and behavior == "neutral":
            behavior = "gaze aversion"

    # -------- GESTURE: HAND FLAPPING --------
    if hands_result.multi_hand_landmarks:
        for hand_landmarks in hands_result.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            movement = compute_hand_movement(hand_landmarks)
            hand_movement_queue.append(movement)
        avg_movement = np.mean(hand_movement_queue)
        if avg_movement > 0.01 and behavior == "neutral":
            behavior = "hand flapping"

    # -------- INTENT INFERENCE --------
    intent = "calm"
    if face_model_pred_label == "sad" and behavior in ["hand flapping", "covering ears"]:
        intent = "overwhelmed"
    elif face_model_pred_label == "neutral" and behavior == "slouching":
        intent = "needs break"
    elif behavior == "gaze aversion":
        intent = "disengaged"
    elif behavior != "neutral":
        intent = "seeking regulation"

    # -------- DISPLAY --------
    font = cv2.FONT_HERSHEY_SIMPLEX
    if face_model_pred_label:
        cv2.putText(frame, f"Emotion: {face_model_pred_label}", (10, 30), font, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"Behavior: {behavior}", (10, 60), font, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Intent: {intent}", (10, 90), font, 0.7, (255, 255, 0), 2)

    # -------- LOGGING --------
    now = time.time()
    # log every frame
    timestamp_ms = int((now - start_time) * 1000.0)
    quality_flag = int(1 if (face_detected and face_confidence >= 0.5) else 0)
    log.append({
        'session_id': session_id,
        'recording_id': recording_id,
        'subject_id': subject_id,
        'timestamp_ms': timestamp_ms,
        'frame_index': frame_index,
        'face_detected': int(1 if face_detected else 0),
        'face_confidence': round(float(face_confidence), 4),
        'face_expr_neutral': round(float(expr_neutral), 4),
        'face_expr_happy': round(float(expr_happy), 4),
        'face_expr_sad': round(float(expr_sad), 4),
        'face_expr_angry': round(float(expr_angry), 4),
        'face_expr_surprise': round(float(expr_surprise), 4),
        'face_model_pred_label': face_model_pred_label,
        'quality_flag': quality_flag
    })

    frame_index += 1

    cv2.imshow("Multimodal Emotion + Behavior Assistant", frame)
    if cv2.waitKey(2) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# -------- SAVE LOGS --------
df = pd.DataFrame(log)
ordered_cols = [
    'session_id',
    'recording_id',
    'subject_id',
    'timestamp_ms',
    'frame_index',
    'face_detectedZ',
    'face_confidence',
    'face_expr_neutral',
    'face_expr_happy',
    'face_expr_sad',
    'face_expr_angry',
    'face_expr_surprise',
    'face_model_pred_label',
    'quality_flag'
]
df = df.reindex(columns=ordered_cols)
df.to_csv("multimodal_emotion_behavior_log.csv", index=False)
print("Log saved to multimodal_emotion_behavior_log.csv")
