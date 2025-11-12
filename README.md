Run locally:

1) Create and activate a venv
2) pip install -r requirements.txt
3) uvicorn app:app --reload --host 127.0.0.1 --port 8000

Test:

POST http://127.0.0.1:8000/analyze/frame with JSON {"imageBase64":"<base64-encoded-jpeg>"}


# Context-Intent Prediction System for Autism Support

A multimodal AI system that analyzes emotional, behavioral, and environmental cues to understand and predict the communication needs of autistic individuals.

## 🎯 System Overview

This system captures three types of cues in real-time:

1. **Emotional Cues** - Facial expressions and emotional states
2. **Behavioral Cues** - Stimming, gaze patterns, body movements, posture
3. **Environmental Cues** - Brightness, noise levels, sensory load

These are fused together and analyzed using either rule-based logic or Gen AI (Claude API) to predict intent.

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Camera + Microphone Input                 │
└──────────────────┬──────────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │   Frame Processing   │
        └──────────┬──────────┘
                   │
     ┌─────────────┴─────────────┐
     │                           │
     ▼                           ▼
┌─────────┐                ┌─────────┐
│ DeepFace│                │MediaPipe│
│ Module  │                │ Module  │
└────┬────┘                └────┬────┘
     │                          │
     ▼                          ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│Emotional │  │Behavioral│  │  Environ │
│ Monitor  │  │ Monitor  │  │  Monitor │
└────┬─────┘  └────┬─────┘  └────┬─────┘
     │             │              │
     └─────────────┼──────────────┘
                   │
                   ▼
        ┌────────────────────┐
        │ Synchronized Logs  │
        │  (CSV Database)    │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │  Intent Predictor  │
        │ (Rule-based + AI)  │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │  Intent Output     │
        │  + Suggestions     │
        └────────────────────┘
```

## 📁 File Structure

```
├── multimodal_context_monitor.py   # Main data collection system
├── intent_predictor.py             # Rule-based intent prediction
├── claude_intent_predictor.py      # Gen AI intent prediction (Claude API)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── context_monitor_log.csv         # Generated CSV logs (created at runtime)
```

## 🚀 Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Set Up Claude API

For advanced Gen AI predictions:

```bash
# Get API key from: https://console.anthropic.com/
export ANTHROPIC_API_KEY='your-api-key-here'
```

### 3. Test Your Setup

```bash
# Test if camera works
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera Error')"

# Test if microphone works  
python -c "import sounddevice as sd; print(sd.query_devices())"
```

## 📖 Usage Guide

### Step 1: Start Data Collection

Run the multimodal context monitor:

```bash
python multimodal_context_monitor.py
```

This will:
- Open your webcam
- Start monitoring emotional, behavioral, and environmental cues
- Display real-time overlays on the video feed
- Save logs to `context_monitor_log.csv`
- Press **'q'** to stop

### Step 2: Analyze Intent (Choose One Method)

#### Method A: Rule-Based Prediction (No API Required)

```bash
python intent_predictor.py monitor
```

#### Method B: Gen AI Prediction (Requires Claude API)

```bash
python claude_intent_predictor.py monitor
```

This continuously analyzes the CSV and predicts intent every 5 seconds.

### Step 3: Interpret Results

The system will output:

```
==========================================
🕐 2025-01-15 14:23:45 | Method: claude_api
==========================================
🔴 Alert Level: HIGH

🎯 Intent: Person is experiencing sensory overload
📂 Category: sensory_overload
📊 Confidence: 87.5%

💭 Reasoning:
   High stimming frequency (45%) combined with
   overstimulating environment (noise 78dB, brightness 210)...

🔑 Key Indicators:
   • Increased hand flapping behavior
   • Environment exceeding comfortable thresholds
   • Stress-related emotions detected 60% of time

✅ Suggested Actions:
   1. Immediately reduce sensory input (dim lights, lower noise)
   2. Offer quiet retreat space
   3. Provide noise-canceling headphones or sunglasses
==========================================
```

## 📊 CSV Log Format

The `context_monitor_log.csv` contains synchronized multimodal data:

| Column | Description | Example |
|--------|-------------|---------|
| `timestamp` | ISO timestamp | 2025-01-15 14:23:45.123 |
| `elapsed_ms` | Milliseconds since start | 45230 |
| `frame_number` | Frame index | 1357 |
| `emotion` | Dominant emotion | sad, happy, neutral |
| `emotion_confidence` | Confidence score | 0.85 |
| `emotion_happy` | Happy probability | 0.12 |
| `emotion_sad` | Sad probability | 0.78 |
| `emotion_angry` | Angry probability | 0.05 |
| `emotion_fear` | Fear probability | 0.03 |
| `emotion_surprise` | Surprise probability | 0.01 |
| `emotion_neutral` | Neutral probability | 0.01 |
| `stimming_detected` | Boolean | True/False |
| `hand_flapping` | Boolean | True/False |
| `rocking` | Boolean | True/False |
| `gaze_aversion` | Boolean | True/False |
| `repetitive_movement` | Movement score | 0.0-1.0 |
| `posture` | Posture state | slouching, upright, neutral |
| `movement_intensity` | Movement intensity | 0.0-1.0 |
| `brightness` | Ambient brightness | 0-255 |
| `noise_db` | Noise level in dB | -60 to 0 |
| `sensory_load` | Environment classification | comfortable, overstimulating, etc. |
| `load_score` | Sensory load score | 0.0-1.0 |

## 🧠 Intent Categories

The system recognizes these intent categories:

| Category | Description | Key Indicators |
|----------|-------------|----------------|
| **calm** | Person is comfortable and regulated | Low stimming, neutral emotion, comfortable environment |
| **self_regulation** | Using stimming positively to stay regulated | Stimming present but no stress emotions |
| **needs_break** | Needs break from social interaction | High gaze aversion, neutral/sad emotion |
| **sensory_overload** | Overwhelmed by sensory input | High sensory load + increased stimming |
| **distress** | Experiencing significant distress | Stress emotions + intense stimming |
| **engaged** | Actively engaged and comfortable | Low emotion variability, minimal stimming |
| **uncomfortable** | Physically or emotionally uncomfortable | Mixed indicators, moderate alert |

## 🎛️ Configuration Options

### Adjust Analysis Window

Change how much history to analyze (default: 90 frames = 3 seconds):

```python
# In intent predictor
result = predictor.predict_intent(window_size=180)  # 6 seconds
```

### Adjust Update Frequency

```python
# In continuous monitoring
predictor.continuous_monitoring(interval=10)  # Update every 10 seconds
```

### Modify Sensory Thresholds

Edit in `multimodal_context_monitor.py`:

```python
# EnvironmentalMonitor.analyze()
if 80 <= brightness <= 180 and 35 <= avg_noise <= 65:
    sensory_load = "comfortable"
    # Adjust these ranges based on individual needs
```

## 🔧 Troubleshooting

### Camera Not Working

```bash
# List available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"

# Change camera index in code
cap = cv2.VideoCapture(1)  # Try different numbers
```

### Microphone Not Working

```bash
# List audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"

# Set specific device in code (in EnvironmentalMonitor)
audio = sd.rec(..., device=DEVICE_ID)
```

### DeepFace Installation Issues

```bash
# Try installing with specific version
pip install deepface==0.0.79

# Or disable emotion detection and use behavioral cues only
# The system will fall back to neutral emotions
```

### Claude API Errors

```bash
# Verify API key
echo $ANTHROPIC_API_KEY

# Test API connection
python -c "import anthropic; client = anthropic.Anthropic(); print('API OK')"

# Fall back to rule-based prediction
python intent_predictor.py monitor
```

## 🎯 Interpreting Results

### Understanding Alert Levels

- 🟢 **None**: Person is comfortable, continue normal interaction
- 🟡 **Low**: Minor adjustments may help (e.g., reduce social demands slightly)
- 🟠 **Medium**: Intervention recommended (e.g., modify environment)
- 🔴 **High**: Immediate action needed (e.g., provide break, reduce stimuli)
- 🚨 **Urgent**: Crisis situation requiring immediate caregiver response

### Key Behavioral Patterns

**Stimming (Self-Stimulatory Behavior)**:
- **Positive context**: Can be calming and self-regulatory
- **Negative context**: May indicate overwhelm or distress
- **Action**: Allow stimming in positive contexts; investigate stressors in negative contexts

**Gaze Aversion**:
- **Does NOT mean**: Disinterest or rudeness
- **Often means**: Processing information, regulating sensory input, or needing space
- **Action**: Don't force eye contact; accept alternative attention signals

**Rocking/Repetitive Movements**:
- **Function**: Self-regulation, sensory input, anxiety reduction
- **Action**: Allow unless causing harm; investigate if intensity increases suddenly

## 📚 Research Background

This system is based on:
- Autism sensory processing research
- Non-verbal communication patterns in autism
- Multimodal behavioral analysis techniques
- Context-aware assistive technology principles

## 🔒 Privacy & Ethics

- All processing happens **locally** on your machine
- Video is **not stored** - only numerical features are logged
- CSV logs contain **no identifying information**
- Designed to **augment** (not replace) human caregivers
- Intent predictions are **suggestions**, not diagnoses

## 🤝 Contributing

Suggestions for improvement:
1. Add more behavioral patterns (e.g., hand-to-face contact)
2. Include vocal analysis (tone, volume)
3. Track interaction patterns over days/weeks
4. Personalized threshold calibration
5. Multi-person tracking

## 📄 License

This project is provided as-is for educational and assistive purposes.

## 🙏 Acknowledgments

Built using:
- OpenCV for computer vision
- MediaPipe for pose/hand/face tracking
- DeepFace for emotion recognition
- Anthropic Claude for intent interpretation

---

**Important Note**: This system is an assistive tool to help caregivers better understand communication needs. It should complement, not replace, professional autism support and human judgment.