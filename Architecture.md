# System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CAMERA + MICROPHONE INPUT                        │
│                     (30 frames per second @ 640x480)                     │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │   Frame at Time T       │
                    │   (RGB image + audio)   │
                    └────────────┬────────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                    │
            ▼                    ▼                    ▼
    ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
    │   PIPELINE 1  │   │   PIPELINE 2  │   │   PIPELINE 3  │
    │   EMOTIONAL   │   │  BEHAVIORAL   │   │ ENVIRONMENTAL │
    └───────┬───────┘   └───────┬───────┘   └───────┬───────┘
            │                   │                    │
            │                   │                    │
    ┌───────▼───────┐   ┌───────▼───────┐   ┌───────▼───────┐
    │   DeepFace    │   │  MediaPipe    │   │ OpenCV + SD   │
    │   Analysis    │   │  Hand/Pose/   │   │ Brightness +  │
    │               │   │  Face Mesh    │   │ Noise Level   │
    └───────┬───────┘   └───────┬───────┘   └───────┬───────┘
            │                   │                    │
            │                   │                    │
    ┌───────▼────────────────────▼─────────────────▼────────┐
    │              FEATURE EXTRACTION                        │
    │                                                        │
    │  • emotion: "sad"              • stimming: True       │
    │  • emotion_confidence: 0.85    • hand_flapping: True  │
    │  • emotion_happy: 0.05         • rocking: False       │
    │  • emotion_sad: 0.78           • gaze_aversion: True  │
    │  • emotion_angry: 0.03         • posture: "slouching" │
    │  • emotion_fear: 0.08          • movement: 0.23       │
    │  • ...                         • ...                  │
    │                                                        │
    │                  • brightness: 145.2                  │
    │                  • noise_db: 58.3                     │
    │                  • sensory_load: "moderate"           │
    │                  • load_score: 0.5                    │
    └───────────────────────────┬────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   LATE FUSION         │
                    │   (Synchronized CSV)  │
                    │                       │
                    │  One row per frame:   │
                    │  [timestamp, all      │
                    │   features combined]  │
                    └───────────┬───────────┘
                                │
                   CSV File: context_monitor_log.csv
                                │
            ┌───────────────────┴───────────────────┐
            │                                       │
            ▼                                       ▼
    ┌────────────────┐                     ┌────────────────┐
    │ RULE-BASED     │                     │  GEN AI        │
    │ PREDICTOR      │                     │  PREDICTOR     │
    │                │                     │  (Claude API)  │
    │ • Fast         │                     │                │
    │ • Offline      │                     │ • Sophisticated│
    │ • Transparent  │                     │ • Nuanced      │
    └────────┬───────┘                     └────────┬───────┘
             │                                      │
             └──────────────┬───────────────────────┘
                            │
                ┌───────────▼───────────┐
                │   INTENT PREDICTION   │
                │                       │
                │ • Intent category     │
                │ • Confidence score    │
                │ • Reasoning/Evidence  │
                │ • Suggested actions   │
                │ • Alert level         │
                └───────────┬───────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │   OUTPUT TO USER      │
                │                       │
                │ Example:              │
                │ 🔴 HIGH ALERT         │
                │ Intent: Sensory       │
                │   overload            │
                │ Confidence: 87.5%     │
                │                       │
                │ Actions:              │
                │ 1. Reduce lights      │
                │ 2. Lower noise        │
                │ 3. Offer quiet space  │
                └───────────────────────┘


═══════════════════════════════════════════════════════════════════════════
                            DATA FLOW TIMELINE
═══════════════════════════════════════════════════════════════════════════

Time: 0ms
├─ Frame 1 captured
├─ Emotional: neutral (0.6)
├─ Behavioral: no stimming, no gaze aversion
├─ Environmental: brightness=120, noise=45dB → comfortable
└─ CSV Row 1: [timestamp, neutral, 0.6, False, False, ...]

Time: 33ms (1 frame later)
├─ Frame 2 captured
├─ Emotional: neutral (0.65)
├─ Behavioral: no stimming, no gaze aversion
├─ Environmental: brightness=122, noise=46dB → comfortable
└─ CSV Row 2: [timestamp, neutral, 0.65, False, False, ...]

Time: 3000ms (90 frames later)
├─ Intent Predictor reads last 90 rows
├─ Aggregates patterns:
│   - Dominant emotion: neutral
│   - Stimming frequency: 5%
│   - Sensory load: comfortable
├─ Predicts: Intent = "calm"
└─ Output: "Person is comfortable, continue current activity"

Time: 15000ms (environmental change)
├─ Frame 450 captured
├─ Emotional: sad (0.78)
├─ Behavioral: stimming=True, hand_flapping=True
├─ Environmental: brightness=210, noise=78dB → overstimulating
└─ CSV Row 450: [timestamp, sad, 0.78, True, True, ...]

Time: 18000ms (3 seconds after change)
├─ Intent Predictor reads last 90 rows (frames 360-450)
├─ Aggregates patterns:
│   - Dominant emotion: sad (60% of time)
│   - Stimming frequency: 45%
│   - Sensory load: overstimulating (70% of time)
├─ Predicts: Intent = "sensory_overload"
└─ Output: "🔴 HIGH ALERT - Person overwhelmed, reduce stimuli"


═══════════════════════════════════════════════════════════════════════════
                         LATE FUSION EXPLAINED
═══════════════════════════════════════════════════════════════════════════

WHY LATE FUSION?

Early Fusion (NOT used):
    Camera → [Combined Neural Network] → Intent
    ❌ Black box, hard to debug
    ❌ Requires retraining for changes
    ❌ One modality failure breaks entire system

Late Fusion (USED):
    Camera → [Emotion NN] → Features ─┐
    Camera → [Behavior NN] → Features ─┼→ [Decision Logic] → Intent
    Camera+Mic → [Environment] → Features ─┘
    ✅ Transparent and interpretable
    ✅ Easy to modify individual pipelines
    ✅ Robust to individual failures
    ✅ Can use different models per modality


═══════════════════════════════════════════════════════════════════════════
                          FILE RELATIONSHIPS
═══════════════════════════════════════════════════════════════════════════

multimodal_context_monitor.py (MAIN DATA COLLECTION)
    ↓ creates
context_monitor_log.csv (SYNCHRONIZED DATABASE)
    ↓ reads
    ├→ intent_predictor.py (RULE-BASED ANALYSIS)
    │     ↓ outputs
    │  Intent predictions (console)
    │
    └→ claude_intent_predictor.py (GEN AI ANALYSIS)
          ↓ outputs
       Intent predictions (console + JSON)

context_monitor_log.csv (SYNCHRONIZED DATABASE)
    ↓ reads
log_analyzer.py (POST-ANALYSIS)
    ↓ outputs
Statistics, episodes, correlations, recommendations


═══════════════════════════════════════════════════════════════════════════
                           DEPLOYMENT FLOW
═══════════════════════════════════════════════════════════════════════════

Step 1: SETUP
    ├─ Install Python 3.8+
    ├─ Install dependencies (pip install -r requirements.txt)
    ├─ Connect camera and microphone
    └─ (Optional) Set ANTHROPIC_API_KEY

Step 2: DATA COLLECTION
    ├─ Run: python multimodal_context_monitor.py
    ├─ System monitors user for 30-60 seconds
    ├─ Press 'q' to stop
    └─ Saves: context_monitor_log.csv

Step 3: INTENT PREDICTION (Choose one)
    ├─ Option A (No API): python intent_predictor.py monitor
    └─ Option B (With API): python claude_intent_predictor.py monitor

Step 4: POST-ANALYSIS
    └─ Run: python log_analyzer.py
        ├─ Summary statistics
        ├─ Episode detection
        ├─ Correlation analysis
        └─ Personalized recommendations


═══════════════════════════════════════════════════════════════════════════
                         CSV STRUCTURE EXAMPLE
═══════════════════════════════════════════════════════════════════════════

timestamp              elapsed frame emotion conf  happy sad  angry ... stimming gaze bright noise load
2025-01-15 14:23:45.123  1234   37   sad    0.85  0.05  0.78 0.03  ... True     False  145   58   moderate
2025-01-15 14:23:45.156  1267   38   sad    0.82  0.06  0.76 0.04  ... True     True   146   59   moderate
2025-01-15 14:23:45.189  1300   39   sad    0.84  0.04  0.79 0.03  ... True     True   148   60   moderate
...                      ...    ...  ...    ...   ...   ...  ...   ... ...      ...    ...   ...  ...

↑                        ↑      ↑    ↑      ↑     ↑     ↑    ↑     ↑   ↑        ↑      ↑     ↑    ↑
Exact timestamp          Time   Seq  Emotion      Emotion scores      Behavioral    Environmental
                         since  #
                         start


All features from ALL three modalities are in ONE row, synchronized by time.
This is the essence of LATE FUSION - independent processing, combined at decision level.

```