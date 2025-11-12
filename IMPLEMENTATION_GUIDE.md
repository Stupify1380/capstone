# Context-Intent Prediction System - Complete Implementation Guide

## 🎯 Project Goal

Build a system that understands what an autistic person is trying to communicate by analyzing:
1. **Emotional cues** (facial expressions)
2. **Behavioral cues** (stimming, gaze, posture)
3. **Environmental cues** (brightness, noise)

Then use **Late Fusion + Generative AI** to predict their intent.

## ✅ What Has Been Fixed

### Problems in Original Code:
1. ❌ **Wrong focus**: Predicting ASD probability instead of current state
2. ❌ **No proper behavioral tracking**: Missing stimming detection
3. ❌ **No fusion mechanism**: Three models not integrated
4. ❌ **Poor CSV structure**: Inconsistent timestamps, separate files

### Solutions Implemented:
1. ✅ **Removed ASD prediction**: Focus on understanding current needs
2. ✅ **Added behavioral detection**: Stimming, rocking, gaze aversion tracked
3. ✅ **Implemented late fusion**: Single CSV with synchronized data
4. ✅ **Proper CSV structure**: Aligned timestamps, all modalities in one row

## 📊 System Architecture (Late Fusion)

```
Time: T1
├── Camera Frame → Emotional Analysis → [emotion scores]
├── Camera Frame → Behavioral Analysis → [stimming, gaze, posture]
├── Camera+Mic → Environmental Analysis → [brightness, noise, load]
└──→ SINGLE CSV ROW: [timestamp, emotion*, behavioral*, environmental*]

Time: T2
├── Camera Frame → Emotional Analysis → [emotion scores]
├── Camera Frame → Behavioral Analysis → [stimming, gaze, posture]  
├── Camera+Mic → Environmental Analysis → [brightness, noise, load]
└──→ SINGLE CSV ROW: [timestamp, emotion*, behavioral*, environmental*]

...after collecting many rows...

CSV Database → Intent Predictor (Rule-based + Gen AI) → Intent + Actions
```

**This is Late Fusion** because:
- Each modality is processed independently
- Results are combined at the decision level (not at feature level)
- Gen AI sees all three modalities' patterns over time
- More flexible and interpretable than early fusion

## 📁 Complete File Structure

```
your_project/
│
├── multimodal_context_monitor.py    # Main data collection (Step 1)
├── intent_predictor.py               # Rule-based prediction (Step 2a)
├── claude_intent_predictor.py        # Gen AI prediction (Step 2b)
├── log_analyzer.py                   # Data analysis tool (Step 3)
│
├── requirements.txt                  # Dependencies
├── README.md                         # User documentation
│
└── context_monitor_log.csv           # Generated during runtime
```

## 🚀 How to Use the System

### Complete Workflow:

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Collect multimodal data (run for 30-60 seconds)
python multimodal_context_monitor.py
# Press 'q' to stop → generates context_monitor_log.csv

# Step 3a: Get intent predictions (rule-based - no API needed)
python intent_predictor.py monitor

# OR Step 3b: Get intent predictions (Gen AI - requires API key)
export ANTHROPIC_API_KEY='your-key'
python claude_intent_predictor.py monitor

# Step 4: Analyze collected data
python log_analyzer.py
```

## 📊 CSV Structure (Late Fusion Format)

Each row represents one frame (~30fps) with all modalities synchronized:

```csv
timestamp,elapsed_ms,frame_number,emotion,emotion_confidence,emotion_happy,emotion_sad,emotion_angry,emotion_fear,emotion_surprise,emotion_neutral,stimming_detected,hand_flapping,rocking,gaze_aversion,repetitive_movement,posture,movement_intensity,brightness,noise_db,sensory_load,load_score
2025-01-15 14:23:45.123,1234,37,sad,0.85,0.05,0.78,0.03,0.08,0.01,0.05,True,True,False,False,0.45,slouching,0.23,145.2,58.3,moderate,0.5
2025-01-15 14:23:45.156,1267,38,sad,0.82,0.06,0.76,0.04,0.08,0.01,0.05,True,True,False,True,0.43,slouching,0.21,146.8,59.1,moderate,0.52
```

**Key Points:**
- **One row = one time point** with all modalities
- **Synchronized timestamps** ensure temporal alignment
- **All features in one place** for easy Gen AI analysis
- **~30 rows per second** for fine-grained analysis

## 🧠 How Intent Prediction Works

### Method 1: Rule-Based (Fast, No API Required)

```python
# Analyzes last 90 frames (3 seconds)
patterns = analyze_recent_window(90)

# Rules like:
if sensory_overload AND high_stimming:
    intent = "Person is overwhelmed"
elif stimming BUT no_stress:
    intent = "Person is self-regulating (positive)"
elif gaze_aversion AND neutral_emotion:
    intent = "Person needs a break"
```

**Pros:**
- Works offline
- Fast (<10ms)
- Transparent logic

**Cons:**
- Limited to predefined rules
- Can't handle complex edge cases

### Method 2: Gen AI with Claude (Sophisticated, Requires API)

```python
# Prepare prompt with aggregated patterns
prompt = f"""
Over the last 3 seconds, observed:
- Emotion: {dominant_emotion} ({emotion_confidence})
- Stimming: {stimming_frequency}% of time
- Gaze aversion: {gaze_frequency}% of time
- Environment: brightness={brightness}, noise={noise_db}dB

What is the person trying to communicate?
"""

# Claude API call
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": prompt}]
)

# Returns:
{
  "intent": "Person experiencing sensory overload",
  "confidence": 0.87,
  "reasoning": "High stimming + overstimulating environment...",
  "suggested_actions": ["Reduce lights", "Offer quiet space"]
}
```

**Pros:**
- Nuanced understanding
- Handles complex patterns
- Natural language explanations

**Cons:**
- Requires API key
- Slower (~1-2 seconds)
- Costs money (but very little)

## 🎛️ Key Configuration Options

### 1. Analysis Window Size

Controls how much history to consider:

```python
# Short window = more reactive
result = predictor.predict_intent(window_size=30)  # 1 second

# Medium window = balanced (default)
result = predictor.predict_intent(window_size=90)  # 3 seconds

# Long window = more stable
result = predictor.predict_intent(window_size=180)  # 6 seconds
```

**Recommendation**: 90 frames (3 seconds) balances reactivity and stability.

### 2. Sensory Thresholds

Adjust for individual differences:

```python
# In EnvironmentalMonitor.analyze()
if 80 <= brightness <= 180 and 35 <= avg_noise <= 65:
    sensory_load = "comfortable"

# Adjust for hypersensitive individual:
if 60 <= brightness <= 120 and 30 <= avg_noise <= 55:
    sensory_load = "comfortable"
```

### 3. Update Frequency

```python
# Continuous monitoring update rate
predictor.continuous_monitoring(interval=3)   # Every 3 seconds (default)
predictor.continuous_monitoring(interval=10)  # Every 10 seconds (less CPU)
```

## 🔍 Understanding Intent Categories

| Category | When It Happens | Key Indicators | Suggested Actions |
|----------|----------------|----------------|-------------------|
| **Calm** | Comfortable and regulated | Low stimming, neutral emotion, comfortable environment | Continue current activity |
| **Self-Regulation** | Using stimming positively | Stimming present but no stress emotions | Allow continued stimming, provide sensory tools |
| **Needs Break** | Socially overwhelmed | High gaze aversion, neutral/sad emotion | Reduce social demands, offer quiet time |
| **Sensory Overload** | Overwhelmed by input | High sensory load + increased stimming | Reduce stimuli immediately, offer retreat |
| **Distress** | Significant discomfort | Stress emotions + intense stimming/rocking | Immediate intervention, check for pain/discomfort |
| **Engaged** | Comfortable and focused | Low emotion variability, minimal stimming | Maintain current environment |
| **Uncomfortable** | Physical or emotional discomfort | Mixed indicators | Investigate and address |

## 🎯 Why This Approach Works

### 1. Late Fusion Benefits

- **Modular**: Each pipeline is independent and can be improved separately
- **Interpretable**: Can see which modality drove the prediction
- **Robust**: If one modality fails, others still work
- **Flexible**: Easy to add new modalities (e.g., vocal tone)

### 2. Gen AI Integration

- **Context-aware**: Understands autism-specific patterns
- **Natural language**: Explains reasoning in caregiver-friendly terms
- **Adaptive**: Learns from prompt examples without retraining
- **Actionable**: Provides specific suggestions, not just labels

### 3. CSV-Based Design

- **Simple**: No complex database setup
- **Portable**: CSV files work everywhere
- **Debuggable**: Can inspect data easily
- **Replayable**: Can re-analyze past sessions

## 📈 Next Steps & Improvements

### Immediate (Week 1):
1. ✅ Test with real users
2. ✅ Calibrate sensory thresholds per individual
3. ✅ Collect baseline data in comfortable conditions

### Short-term (Month 1):
1. Add vocal analysis (tone, volume, speech patterns)
2. Track patterns over multiple sessions
3. Build personalized baseline profiles
4. Add more behavioral patterns (hand-to-face, pacing)

### Medium-term (Month 2-3):
1. Multi-person tracking (group situations)
2. Mobile app version (smartphone camera)
3. Real-time alerts for caregivers
4. Historical trend analysis

### Long-term (Month 4+):
1. Integration with AAC devices
2. Predictive alerts (predict overload before it happens)
3. Longitudinal studies
4. Clinical validation

## 🧪 Testing & Validation

### Test Scenarios:

**Scenario 1: Sensory Overload**
- Turn on bright lights + play loud music
- Expected: System detects high sensory load → predicts "sensory_overload"
- Expected actions: "Reduce stimuli", "Offer quiet space"

**Scenario 2: Self-Regulation**
- Comfortable environment + voluntary stimming
- Expected: System detects stimming without stress → predicts "self_regulation"
- Expected actions: "Allow stimming", "Provide sensory tools"

**Scenario 3: Need for Break**
- After 30 minutes of interaction
- Expected: Increased gaze aversion → predicts "needs_break"
- Expected actions: "Reduce social demands", "Offer break"

### Validation Metrics:

1. **Caregiver Agreement**: Do caregivers agree with predictions?
2. **Intervention Effectiveness**: Do suggested actions help?
3. **False Positive Rate**: How often is system wrong?
4. **Response Time**: Time from state change to detection

## ⚠️ Limitations & Ethics

### Current Limitations:

1. **Single person only**: Can't track multiple people simultaneously
2. **Lighting dependent**: Poor performance in very dark/bright conditions
3. **CPU intensive**: May be slow on old computers
4. **Not diagnostic**: Cannot diagnose autism or other conditions
5. **Cultural factors**: Trained primarily on Western facial expressions

### Ethical Considerations:

1. **Privacy**: Video is processed locally, not stored or transmitted
2. **Consent**: Always get consent before monitoring
3. **Augmentation, not replacement**: Meant to help caregivers, not replace them
4. **No medical claims**: This is assistive technology, not medical diagnosis
5. **Individual differences**: System should be calibrated per person

## 💡 Tips for Best Results

### 1. Calibration Period

Run the system for 30-60 minutes in various conditions to establish baseline:
- Comfortable environment
- During preferred activities
- Different times of day

### 2. Lighting Setup

- **Best**: Soft, indirect lighting (brightness 80-180)
- **Avoid**: Direct sunlight, flickering lights
- **Tip**: Add dimmable lights for quick adjustments

### 3. Microphone Placement

- Place 2-3 feet from subject
- Avoid HVAC vents, fans
- Use external mic for better quality

### 4. Interpretation

- Look for **patterns** over time, not single frames
- Consider **context**: same behavior can mean different things
- Trust **caregivers' judgment** over system predictions
- Use system to **notice** what you might have missed

## 📚 Additional Resources

### Autism & Communication:
- ASAN (Autistic Self Advocacy Network)
- Research on autism communication patterns
- AAC (Augmentative and Alternative Communication)

### Technical:
- MediaPipe documentation
- DeepFace GitHub repository
- Anthropic Claude API docs
- OpenCV tutorials

## 🆘 Support & Troubleshooting

### Common Issues:

**"No module named 'deepface'"**
```bash
pip install deepface==0.0.79
```

**"Camera not working"**
```bash
# Try different camera index
cap = cv2.VideoCapture(1)  # or 2, 3, etc.
```

**"Claude API errors"**
```bash
# Verify API key
echo $ANTHROPIC_API_KEY

# Use rule-based fallback
python intent_predictor.py monitor
```

**"System is slow"**
```python
# Reduce frame rate
if frame_count % 3 == 0:  # Process every 3rd frame
    process_frame(frame)
```

### Getting Help:

1. Check README.md for basic troubleshooting
2. Review error messages carefully
3. Test individual components separately
4. Fall back to rule-based prediction if Gen AI fails

## ✅ Project Completion Checklist

- [x] Emotional cue detection (DeepFace)
- [x] Behavioral cue detection (MediaPipe)
- [x] Environmental cue detection (brightness, noise)
- [x] Synchronized CSV logging (late fusion format)
- [x] Rule-based intent prediction
- [x] Gen AI intent prediction (Claude API)
- [x] Real-time monitoring system
- [x] Data analysis and visualization
- [x] Complete documentation

## 🎉 Summary

You now have a complete context-intent prediction system that:

1. ✅ Captures emotional, behavioral, and environmental cues
2. ✅ Uses late fusion to combine modalities
3. ✅ Predicts intent using either rules or Gen AI
4. ✅ Provides actionable suggestions for caregivers
5. ✅ Logs everything to CSV for analysis
6. ✅ Works offline (with rule-based mode)
7. ✅ Is modular and extensible

**The system is ready to use!** Start with the rule-based prediction to test, then add Claude API for more sophisticated analysis.

Good luck with your project! 🚀