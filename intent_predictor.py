"""
Intent Prediction System using Generative AI
Analyzes multimodal logs to predict what the autistic individual is trying to communicate
"""

import pandas as pd
import json
from datetime import datetime

class IntentPredictor:
    """
    Uses rule-based patterns and prepares data for Gen AI interpretation
    """
    
    def __init__(self, log_file="context_monitor_log.csv"):
        """Load the multimodal context logs"""
        try:
            self.df = pd.read_csv(log_file)
            print(f"✅ Loaded {len(self.df)} log entries from {log_file}")
        except Exception as e:
            print(f"❌ Error loading logs: {e}")
            self.df = None
    
    def analyze_recent_window(self, window_size=90):
        """
        Analyze the most recent N frames (default 3 seconds at 30fps)
        Returns a summary of patterns
        """
        if self.df is None or len(self.df) == 0:
            return None
        
        # Get recent data
        recent = self.df.tail(window_size)
        
        # Aggregate behavioral patterns
        patterns = {
            # Emotional patterns
            'dominant_emotion': recent['emotion'].mode()[0] if len(recent) > 0 else 'neutral',
            'emotion_variability': recent['emotion'].nunique(),
            'avg_emotion_confidence': round(recent['emotion_confidence'].mean(), 3),
            'stress_emotions': sum(recent['emotion'].isin(['angry', 'fear', 'sad'])),
            
            # Behavioral patterns
            'stimming_frequency': round(recent['stimming_detected'].sum() / len(recent), 3),
            'gaze_aversion_frequency': round(recent['gaze_aversion'].sum() / len(recent), 3),
            'hand_flapping_detected': recent['hand_flapping'].any(),
            'rocking_detected': recent['rocking'].any(),
            'avg_movement_intensity': round(recent['movement_intensity'].mean(), 3),
            
            # Environmental context
            'avg_brightness': round(recent['brightness'].mean(), 1),
            'avg_noise_db': round(recent['noise_db'].mean(), 1),
            'dominant_sensory_load': recent['sensory_load'].mode()[0] if len(recent) > 0 else 'moderate',
            'sensory_stress': sum(recent['sensory_load'].isin(['overstimulating', 'high'])),
            
            # Posture
            'posture_pattern': recent['posture'].mode()[0] if len(recent) > 0 else 'neutral',
            
            # Metadata
            'window_duration_seconds': window_size / 30,  # Assuming 30fps
            'total_frames_analyzed': len(recent)
        }
        
        return patterns
    
    def rule_based_intent(self, patterns):
        """
        Rule-based intent classification (works without Gen AI)
        """
        if patterns is None:
            return "insufficient_data", 0.0, "Not enough data collected yet"
        
        intent = "calm"
        confidence = 0.5
        explanation = ""
        
        # Pattern 1: Sensory Overload
        if (patterns['sensory_stress'] > patterns['total_frames_analyzed'] * 0.4 and
            patterns['stimming_frequency'] > 0.3):
            intent = "sensory_overload"
            confidence = 0.85
            explanation = (
                "Person appears overwhelmed by sensory input. "
                f"Environment is {patterns['dominant_sensory_load']} "
                f"with brightness at {patterns['avg_brightness']} and noise at {patterns['avg_noise_db']} dB. "
                "Increased stimming behavior detected. "
                "**Suggested action: Reduce sensory input, offer quiet space, dim lights.**"
            )
        
        # Pattern 2: Seeking Comfort/Regulation
        elif patterns['stimming_frequency'] > 0.5 and patterns['stress_emotions'] < 10:
            intent = "self_regulation"
            confidence = 0.75
            explanation = (
                "Person is engaging in self-regulatory behaviors (stimming). "
                "This appears to be calming rather than distress-based. "
                "**Suggested action: Allow continued stimming, provide sensory tools if available.**"
            )
        
        # Pattern 3: Disengagement/Need for Break
        elif (patterns['gaze_aversion_frequency'] > 0.6 and
              patterns['dominant_emotion'] in ['neutral', 'sad']):
            intent = "needs_break"
            confidence = 0.80
            explanation = (
                "Person is showing signs of disengagement with frequent gaze aversion. "
                f"Posture is {patterns['posture_pattern']}. "
                "**Suggested action: Offer a break, reduce social demands.**"
            )
        
        # Pattern 4: Distress
        elif (patterns['stress_emotions'] > patterns['total_frames_analyzed'] * 0.5 and
              (patterns['hand_flapping_detected'] or patterns['rocking_detected'])):
            intent = "distress"
            confidence = 0.90
            explanation = (
                f"Person showing signs of distress with {patterns['dominant_emotion']} emotion. "
                "Repetitive behaviors (hand flapping or rocking) are pronounced. "
                "**Suggested action: Immediate intervention needed - check for discomfort, "
                "remove stressors, provide comfort items.**"
            )
        
        # Pattern 5: Focused/Engaged
        elif (patterns['emotion_variability'] <= 2 and
              patterns['dominant_emotion'] in ['neutral', 'happy'] and
              patterns['stimming_frequency'] < 0.2):
            intent = "engaged"
            confidence = 0.70
            explanation = (
                "Person appears calm and engaged. "
                f"Environment is {patterns['dominant_sensory_load']}. "
                "**Suggested action: Continue current activity, maintain environment.**"
            )
        
        # Default: Neutral
        else:
            intent = "neutral"
            confidence = 0.60
            explanation = (
                "Person's state is neutral with no strong indicators of specific needs. "
                f"Emotion: {patterns['dominant_emotion']}, "
                f"Environment: {patterns['dominant_sensory_load']}. "
                "**Suggested action: Continue monitoring.**"
            )
        
        return intent, confidence, explanation
    
    def prepare_for_gen_ai(self, patterns):
        """
        Prepare a structured prompt for a generative AI model
        This formats the data for Claude/GPT/other LLMs
        """
        prompt = f"""You are an assistant helping caregivers understand the needs of an autistic individual through multimodal behavioral analysis.

Based on the following observed patterns over the last {patterns['window_duration_seconds']:.1f} seconds, provide an interpretation of what the person might be trying to communicate:

**EMOTIONAL STATE:**
- Dominant emotion: {patterns['dominant_emotion']}
- Emotion confidence: {patterns['avg_emotion_confidence']}
- Stress-related emotions detected: {patterns['stress_emotions']} times
- Emotional variability: {patterns['emotion_variability']} different emotions observed

**BEHAVIORAL PATTERNS:**
- Stimming frequency: {patterns['stimming_frequency']*100:.1f}% of the time
- Gaze aversion frequency: {patterns['gaze_aversion_frequency']*100:.1f}% of the time
- Hand flapping: {'Yes' if patterns['hand_flapping_detected'] else 'No'}
- Rocking: {'Yes' if patterns['rocking_detected'] else 'No'}
- Movement intensity: {patterns['avg_movement_intensity']}
- Posture: {patterns['posture_pattern']}

**ENVIRONMENTAL CONTEXT:**
- Brightness level: {patterns['avg_brightness']} (ideal: 80-180)
- Noise level: {patterns['avg_noise_db']} dB (ideal: 35-65)
- Sensory load: {patterns['dominant_sensory_load']}
- Times environment was overstimulating: {patterns['sensory_stress']}

Please provide:
1. **Intent**: What is the person trying to communicate? (e.g., "I need a break", "I'm overwhelmed", "I'm comfortable", "I need help")
2. **Confidence**: How confident are you in this interpretation? (0-100%)
3. **Reasoning**: Brief explanation of which patterns led to this conclusion
4. **Suggested Actions**: 2-3 concrete steps a caregiver could take

Format your response as JSON:
{{
  "intent": "string",
  "confidence": float,
  "reasoning": "string",
  "suggested_actions": ["action1", "action2", "action3"]
}}
"""
        return prompt
    
    def predict_intent(self, window_size=90, use_gen_ai=False):
        """
        Main prediction function
        
        Args:
            window_size: Number of recent frames to analyze
            use_gen_ai: If True, prepares prompt for external LLM (you'll need to call API separately)
        
        Returns:
            Dictionary with intent prediction and explanation
        """
        patterns = self.analyze_recent_window(window_size)
        
        if patterns is None:
            return {
                'intent': 'insufficient_data',
                'confidence': 0.0,
                'explanation': 'Not enough data collected yet',
                'patterns': None,
                'gen_ai_prompt': None
            }
        
        # Get rule-based prediction
        intent, confidence, explanation = self.rule_based_intent(patterns)
        
        result = {
            'intent': intent,
            'confidence': confidence,
            'explanation': explanation,
            'patterns': patterns,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        if use_gen_ai:
            result['gen_ai_prompt'] = self.prepare_for_gen_ai(patterns)
        
        return result
    
    def continuous_monitoring(self, update_interval=3):
        """
        Continuously monitor and predict intent
        Reloads CSV and makes predictions every update_interval seconds
        """
        import time
        
        print(f"\n🔄 Starting continuous intent monitoring...")
        print(f"📊 Updating every {update_interval} seconds")
        print("📌 Press Ctrl+C to stop\n")
        
        try:
            while True:
                # Reload the CSV (it's being written by the monitor)
                try:
                    self.df = pd.read_csv("context_monitor_log.csv")
                except:
                    print("⏳ Waiting for log file...")
                    time.sleep(update_interval)
                    continue
                
                # Make prediction
                result = self.predict_intent(window_size=90)
                
                # Display
                print(f"\n{'='*60}")
                print(f"🕐 {result['timestamp']}")
                print(f"{'='*60}")
                print(f"🎯 Intent: {result['intent'].upper()}")
                print(f"📊 Confidence: {result['confidence']*100:.1f}%")
                print(f"\n💡 {result['explanation']}")
                print(f"{'='*60}\n")
                
                time.sleep(update_interval)
        
        except KeyboardInterrupt:
            print("\n\n👋 Monitoring stopped")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        # Continuous monitoring mode
        predictor = IntentPredictor()
        predictor.continuous_monitoring(update_interval=3)
    else:
        # Single prediction mode
        print("Intent Prediction System")
        print("=" * 50)
        
        predictor = IntentPredictor()
        
        if predictor.df is not None:
            result = predictor.predict_intent(use_gen_ai=True)
            
            print(f"\n🎯 Predicted Intent: {result['intent']}")
            print(f"📊 Confidence: {result['confidence']*100:.1f}%")
            print(f"\n💡 Explanation:\n{result['explanation']}")
            
            if result['gen_ai_prompt']:
                print(f"\n\n{'='*50}")
                print("📝 Gen AI Prompt (send this to Claude/GPT API):")
                print(f"{'='*50}\n")
                print(result['gen_ai_prompt'])
        
        print("\n\n💡 To run continuous monitoring, use:")
        print("   python intent_predictor.py monitor")