"""
Multimodal Context-Intent Monitor for Autism Support
Runs three parallel pipelines: Emotional, Behavioral, Environmental
"""

import cv2
import sounddevice as sd
import numpy as np
import pandas as pd
import time
from datetime import datetime
from collections import deque
import threading
import queue

# ============================================================================
# EMOTIONAL CUE DETECTION
# ============================================================================
class EmotionalMonitor:
    def __init__(self):
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            self.available = True
        except:
            print("⚠️ DeepFace not available - emotions will be set to neutral")
            self.available = False
    
    def analyze(self, frame):
        """Analyze emotional state from facial expressions"""
        if not self.available:
            return {
                'dominant_emotion': 'neutral',
                'emotion_confidence': 0.0,
                'emotion_scores': {
                    'happy': 0.0, 'sad': 0.0, 'angry': 0.0, 
                    'fear': 0.0, 'surprise': 0.0, 'neutral': 1.0
                }
            }
        
        try:
            result = self.DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            if isinstance(result, list):
                result = result[0]
            
            emotions = result.get('emotion', {})
            dominant = result.get('dominant_emotion', 'neutral')
            
            # Normalize scores to 0-1
            total = sum(emotions.values())
            if total > 0:
                emotion_scores = {k: v/total for k, v in emotions.items()}
            else:
                emotion_scores = emotions
            
            confidence = emotion_scores.get(dominant, 0.0)
            
            return {
                'dominant_emotion': dominant,
                'emotion_confidence': round(confidence, 3),
                'emotion_scores': {k: round(v, 3) for k, v in emotion_scores.items()}
            }
        except:
            return {
                'dominant_emotion': 'neutral',
                'emotion_confidence': 0.0,
                'emotion_scores': {
                    'happy': 0.0, 'sad': 0.0, 'angry': 0.0,
                    'fear': 0.0, 'surprise': 0.0, 'neutral': 1.0
                }
            }


# ============================================================================
# BEHAVIORAL CUE DETECTION
# ============================================================================
class BehavioralMonitor:
    def __init__(self):
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.mp_pose = mp.solutions.pose
            self.mp_face = mp.solutions.face_mesh
            
            self.hands = self.mp_hands.Hands(
                min_detection_confidence=0.5, 
                min_tracking_confidence=0.5
            )
            self.pose = self.mp_pose.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.face_mesh = self.mp_face.solutions.FaceMesh(refine_landmarks=True)
            self.available = True
            
            # For tracking repetitive movements
            self.hand_positions = deque(maxlen=30)  # 1 second at 30fps
            self.head_positions = deque(maxlen=30)
            
        except:
            print("⚠️ MediaPipe not available - behavioral detection disabled")
            self.available = False
    
    def analyze(self, frame):
        """Detect behavioral patterns relevant to autism"""
        if not self.available:
            return {
                'stimming_detected': False,
                'hand_flapping': False,
                'rocking': False,
                'gaze_aversion': False,
                'repetitive_movement_score': 0.0,
                'posture': 'unknown',
                'movement_intensity': 0.0
            }
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Initialize results
        behaviors = {
            'stimming_detected': False,
            'hand_flapping': False,
            'rocking': False,
            'gaze_aversion': False,
            'repetitive_movement_score': 0.0,
            'posture': 'neutral',
            'movement_intensity': 0.0
        }
        
        # Process hands
        hands_result = self.hands.process(rgb)
        if hands_result.multi_hand_landmarks:
            for hand_lm in hands_result.multi_hand_landmarks:
                # Track hand movement
                wrist = hand_lm.landmark[0]
                hand_pos = np.array([wrist.x, wrist.y])
                self.hand_positions.append(hand_pos)
                
                # Detect hand flapping (rapid up-down movement)
                if len(self.hand_positions) >= 20:
                    positions = np.array(list(self.hand_positions))
                    y_movement = np.diff(positions[:, 1])
                    
                    # Look for oscillating pattern
                    if len(y_movement) > 0:
                        movement_intensity = np.std(y_movement)
                        sign_changes = np.sum(np.diff(np.sign(y_movement)) != 0)
                        
                        behaviors['movement_intensity'] = round(float(movement_intensity), 3)
                        
                        # Hand flapping: rapid oscillation
                        if sign_changes > 8 and movement_intensity > 0.02:
                            behaviors['hand_flapping'] = True
                            behaviors['stimming_detected'] = True
        
        # Process pose for rocking and posture
        pose_result = self.pose.process(rgb)
        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks.landmark
            
            # Get shoulder and hip positions
            l_shoulder = lm[11]  # Left shoulder
            r_shoulder = lm[12]  # Right shoulder
            l_hip = lm[23]       # Left hip
            
            # Track head position for rocking
            nose = lm[0]
            head_pos = np.array([nose.x, nose.y])
            self.head_positions.append(head_pos)
            
            # Detect rocking (repetitive forward-backward or side-to-side)
            if len(self.head_positions) >= 20:
                positions = np.array(list(self.head_positions))
                x_movement = np.diff(positions[:, 0])
                
                if len(x_movement) > 0:
                    sign_changes = np.sum(np.diff(np.sign(x_movement)) != 0)
                    movement_range = np.ptp(positions[:, 0])
                    
                    # Rocking: oscillating head movement
                    if sign_changes > 6 and movement_range > 0.05:
                        behaviors['rocking'] = True
                        behaviors['stimming_detected'] = True
                        behaviors['repetitive_movement_score'] = round(float(movement_range * 10), 3)
            
            # Check posture
            shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
            hip_y = l_hip.y
            vertical_diff = abs(shoulder_y - hip_y)
            
            if vertical_diff < 0.15:
                behaviors['posture'] = 'slouching'
            elif vertical_diff > 0.25:
                behaviors['posture'] = 'upright'
            else:
                behaviors['posture'] = 'neutral'
        
        # Process face mesh for gaze
        face_result = self.face_mesh.process(rgb)
        if face_result.multi_face_landmarks:
            face_lm = face_result.multi_face_landmarks[0].landmark
            
            # Simplified gaze detection using iris landmarks
            left_iris = face_lm[474]
            right_iris = face_lm[479]
            left_outer = face_lm[33]
            left_inner = face_lm[133]
            
            # Calculate iris position relative to eye corners
            eye_width = abs(left_outer.x - left_inner.x)
            eye_center_x = (left_outer.x + left_inner.x) / 2
            iris_offset = abs(left_iris.x - eye_center_x)
            
            # Gaze aversion: iris significantly offset from center
            if iris_offset > eye_width * 0.25:
                behaviors['gaze_aversion'] = True
        
        return behaviors


# ============================================================================
# ENVIRONMENTAL CUE DETECTION
# ============================================================================
class EnvironmentalMonitor:
    def __init__(self, audio_duration=0.5, sample_rate=16000):
        self.audio_duration = audio_duration
        self.sample_rate = sample_rate
        self.noise_history = deque(maxlen=10)
    
    def measure_brightness(self, frame):
        """Calculate average brightness from frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        return round(float(brightness), 2)
    
    def measure_noise(self):
        """Measure ambient noise level in dB"""
        try:
            audio = sd.rec(
                int(self.audio_duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype='float64'
            )
            sd.wait()
            
            rms = np.sqrt(np.mean(audio**2))
            db = 20 * np.log10(rms + 1e-6)
            self.noise_history.append(db)
            
            return round(float(db), 2)
        except:
            return -60.0  # Default quiet value if audio fails
    
    def analyze(self, frame):
        """Analyze environmental conditions"""
        brightness = self.measure_brightness(frame)
        noise_db = self.measure_noise()
        
        # Calculate moving average for noise
        if len(self.noise_history) > 0:
            avg_noise = np.mean(self.noise_history)
        else:
            avg_noise = noise_db
        
        # Classify sensory load
        if 80 <= brightness <= 180 and 35 <= avg_noise <= 65:
            sensory_load = "comfortable"
            load_score = 0.5
        elif brightness > 200 and avg_noise > 70:
            sensory_load = "overstimulating"
            load_score = 0.9
        elif brightness < 50 and avg_noise < 30:
            sensory_load = "understimulating"
            load_score = 0.2
        elif brightness > 200 or avg_noise > 70:
            sensory_load = "high"
            load_score = 0.75
        elif brightness < 60 or avg_noise < 35:
            sensory_load = "low"
            load_score = 0.35
        else:
            sensory_load = "moderate"
            load_score = 0.5
        
        return {
            'brightness': brightness,
            'noise_db': round(float(avg_noise), 2),
            'noise_current': noise_db,
            'sensory_load': sensory_load,
            'load_score': round(float(load_score), 3)
        }


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================
class MultimodalContextMonitor:
    def __init__(self):
        self.emotional = EmotionalMonitor()
        self.behavioral = BehavioralMonitor()
        self.environmental = EnvironmentalMonitor()
        
        self.logs = []
        self.start_time = time.time()
        self.frame_count = 0
        
        print("✅ Multimodal Context Monitor initialized")
        print("📊 Tracking: Emotional + Behavioral + Environmental cues")
    
    def process_frame(self, frame):
        """Process one frame through all pipelines"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        elapsed_ms = int((time.time() - self.start_time) * 1000)
        
        # Run all three monitors
        emotional_data = self.emotional.analyze(frame)
        behavioral_data = self.behavioral.analyze(frame)
        environmental_data = self.environmental.analyze(frame)
        
        # Combine into single log entry
        log_entry = {
            # Metadata
            'timestamp': timestamp,
            'elapsed_ms': elapsed_ms,
            'frame_number': self.frame_count,
            
            # Emotional cues
            'emotion': emotional_data['dominant_emotion'],
            'emotion_confidence': emotional_data['emotion_confidence'],
            'emotion_happy': emotional_data['emotion_scores'].get('happy', 0.0),
            'emotion_sad': emotional_data['emotion_scores'].get('sad', 0.0),
            'emotion_angry': emotional_data['emotion_scores'].get('angry', 0.0),
            'emotion_fear': emotional_data['emotion_scores'].get('fear', 0.0),
            'emotion_surprise': emotional_data['emotion_scores'].get('surprise', 0.0),
            'emotion_neutral': emotional_data['emotion_scores'].get('neutral', 0.0),
            
            # Behavioral cues
            'stimming_detected': behavioral_data['stimming_detected'],
            'hand_flapping': behavioral_data['hand_flapping'],
            'rocking': behavioral_data['rocking'],
            'gaze_aversion': behavioral_data['gaze_aversion'],
            'repetitive_movement': behavioral_data['repetitive_movement_score'],
            'posture': behavioral_data['posture'],
            'movement_intensity': behavioral_data['movement_intensity'],
            
            # Environmental cues
            'brightness': environmental_data['brightness'],
            'noise_db': environmental_data['noise_db'],
            'sensory_load': environmental_data['sensory_load'],
            'load_score': environmental_data['load_score']
        }
        
        self.logs.append(log_entry)
        self.frame_count += 1
        
        return log_entry, emotional_data, behavioral_data, environmental_data
    
    def get_current_summary(self):
        """Get summary of recent observations (last 30 frames)"""
        if len(self.logs) < 5:
            return "Collecting data..."
        
        recent = self.logs[-30:]
        
        # Emotional summary
        emotions = [log['emotion'] for log in recent]
        dominant_emotion = max(set(emotions), key=emotions.count)
        
        # Behavioral summary
        stimming_count = sum(1 for log in recent if log['stimming_detected'])
        gaze_aversion_count = sum(1 for log in recent if log['gaze_aversion'])
        
        # Environmental summary
        sensory_loads = [log['sensory_load'] for log in recent]
        dominant_load = max(set(sensory_loads), key=sensory_loads.count)
        
        summary = f"Emotion: {dominant_emotion} | "
        
        if stimming_count > 5:
            summary += "Stimming | "
        if gaze_aversion_count > 10:
            summary += "Avoiding eye contact | "
        
        summary += f"Environment: {dominant_load}"
        
        return summary
    
    def save_logs(self, filename="context_monitor_log.csv"):
        """Save all logs to CSV"""
        if not self.logs:
            print("⚠️ No data to save")
            return
        
        df = pd.DataFrame(self.logs)
        df.to_csv(filename, index=False)
        print(f"\n✅ Saved {len(self.logs)} entries to '{filename}'")
    
    def run(self):
        """Main loop - capture and process video"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("\n🎥 Starting monitoring...")
        print("📌 Press 'q' to stop and save logs\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Cannot read frame")
                    break
                
                # Process frame
                log_entry, emotional, behavioral, environmental = self.process_frame(frame)
                
                # Create display copy
                display = frame.copy()
                
                # Draw overlays
                y_pos = 30
                cv2.putText(display, f"Emotion: {log_entry['emotion']} ({log_entry['emotion_confidence']:.2f})",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                y_pos += 30
                
                if behavioral['stimming_detected']:
                    stim_type = "hand flapping" if behavioral['hand_flapping'] else "rocking"
                    cv2.putText(display, f"Stimming: {stim_type}",
                               (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                    y_pos += 30
                
                if behavioral['gaze_aversion']:
                    cv2.putText(display, "Gaze: Averted",
                               (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
                    y_pos += 30
                
                cv2.putText(display, f"Brightness: {log_entry['brightness']:.0f}",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 30
                
                cv2.putText(display, f"Noise: {log_entry['noise_db']:.1f} dB",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 30
                
                cv2.putText(display, f"Sensory: {log_entry['sensory_load']}",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
                
                # Show summary at bottom
                summary = self.get_current_summary()
                cv2.putText(display, summary, (10, display.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow("Multimodal Context Monitor", display)
                
                # Console output every 30 frames
                if self.frame_count % 30 == 0:
                    print(f"[Frame {self.frame_count}] {summary}")
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.save_logs()


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    monitor = MultimodalContextMonitor()
    monitor.run()