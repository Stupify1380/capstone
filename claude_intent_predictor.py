"""
Intent Predictor with Claude API Integration
Uses Anthropic's Claude API to provide nuanced intent predictions
"""

import pandas as pd
import json
from datetime import datetime
import time

try:
    import anthropic
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False
    print("⚠️ anthropic package not installed. Run: pip install anthropic")


class ClaudeIntentPredictor:
    """
    Intent prediction using Claude API for sophisticated analysis
    """
    
    def __init__(self, log_file="context_monitor_log.csv", api_key=None):
        """
        Initialize with Claude API
        
        Args:
            log_file: Path to the CSV log file
            api_key: Your Anthropic API key (or set ANTHROPIC_API_KEY env variable)
        """
        # Load logs
        try:
            self.df = pd.read_csv(log_file)
            print(f"✅ Loaded {len(self.df)} log entries")
        except Exception as e:
            print(f"❌ Error loading logs: {e}")
            self.df = None
        
        # Initialize Claude client
        if CLAUDE_AVAILABLE:
            try:
                self.client = anthropic.Anthropic(api_key=api_key)
                print("✅ Claude API initialized")
            except Exception as e:
                print(f"⚠️ Claude API error: {e}")
                self.client = None
        else:
            self.client = None
    
    def analyze_recent_window(self, window_size=90):
        """Analyze recent behavioral patterns"""
        if self.df is None or len(self.df) == 0:
            return None
        
        recent = self.df.tail(window_size)
        
        patterns = {
            # Emotional
            'dominant_emotion': recent['emotion'].mode()[0] if len(recent) > 0 else 'neutral',
            'emotion_confidence': round(recent['emotion_confidence'].mean(), 3),
            'emotion_variability': recent['emotion'].nunique(),
            'stress_emotions_pct': round(sum(recent['emotion'].isin(['angry', 'fear', 'sad'])) / len(recent) * 100, 1),
            
            # Emotional scores
            'avg_happy': round(recent['emotion_happy'].mean(), 3),
            'avg_sad': round(recent['emotion_sad'].mean(), 3),
            'avg_angry': round(recent['emotion_angry'].mean(), 3),
            'avg_fear': round(recent['emotion_fear'].mean(), 3),
            
            # Behavioral
            'stimming_frequency_pct': round(recent['stimming_detected'].sum() / len(recent) * 100, 1),
            'gaze_aversion_frequency_pct': round(recent['gaze_aversion'].sum() / len(recent) * 100, 1),
            'hand_flapping': 'Yes' if recent['hand_flapping'].any() else 'No',
            'rocking': 'Yes' if recent['rocking'].any() else 'No',
            'avg_movement_intensity': round(recent['movement_intensity'].mean(), 3),
            'posture_pattern': recent['posture'].mode()[0] if len(recent) > 0 else 'neutral',
            
            # Environmental
            'avg_brightness': round(recent['brightness'].mean(), 1),
            'avg_noise_db': round(recent['noise_db'].mean(), 1),
            'dominant_sensory_load': recent['sensory_load'].mode()[0] if len(recent) > 0 else 'moderate',
            'overstimulating_pct': round(sum(recent['sensory_load'].isin(['overstimulating', 'high'])) / len(recent) * 100, 1),
            
            # Metadata
            'window_duration_seconds': round(window_size / 30, 1),
            'total_frames': len(recent)
        }
        
        return patterns
    
    def build_claude_prompt(self, patterns):
        """Build a comprehensive prompt for Claude"""
        prompt = f"""You are an expert assistant helping caregivers understand the communication needs of autistic individuals through behavioral analysis. Your role is to interpret multimodal data (emotional, behavioral, and environmental) to predict what the person is trying to express.

**OBSERVED DATA** (Last {patterns['window_duration_seconds']} seconds, {patterns['total_frames']} frames):

**Emotional State:**
- Dominant emotion: {patterns['dominant_emotion']} (confidence: {patterns['emotion_confidence']})
- Emotion variability: {patterns['emotion_variability']} different emotions
- Stress emotions: {patterns['stress_emotions_pct']}% of the time
- Average emotion scores: Happy={patterns['avg_happy']}, Sad={patterns['avg_sad']}, Angry={patterns['avg_angry']}, Fear={patterns['avg_fear']}

**Behavioral Patterns:**
- Stimming detected: {patterns['stimming_frequency_pct']}% of the time
- Gaze aversion: {patterns['gaze_aversion_frequency_pct']}% of the time
- Hand flapping: {patterns['hand_flapping']}
- Body rocking: {patterns['rocking']}
- Movement intensity: {patterns['avg_movement_intensity']} (scale 0-1)
- Posture: {patterns['posture_pattern']}

**Environmental Context:**
- Brightness: {patterns['avg_brightness']} (comfortable range: 80-180)
- Noise level: {patterns['avg_noise_db']} dB (comfortable range: 35-65 dB)
- Sensory load: {patterns['dominant_sensory_load']}
- Overstimulating conditions: {patterns['overstimulating_pct']}% of the time

**YOUR TASK:**
Based on research about autism communication and sensory processing:
1. Determine the most likely intent or need the person is expressing
2. Assess your confidence level
3. Explain which specific patterns led to your conclusion
4. Provide 2-3 actionable recommendations for caregivers

Consider that:
- Stimming can be self-regulatory (positive) or stress-response (negative)
- Gaze aversion doesn't mean disinterest - it can aid concentration
- Sensory overload may not be immediately apparent emotionally
- Context matters: same behavior can mean different things

Respond in this JSON format:
{{
  "intent": "clear description of what the person is trying to communicate",
  "intent_category": "one of: calm, self_regulation, needs_break, sensory_overload, distress, seeking_attention, engaged, uncomfortable",
  "confidence": 0.85,
  "reasoning": "detailed explanation of which patterns led to this conclusion",
  "key_indicators": ["indicator 1", "indicator 2", "indicator 3"],
  "suggested_actions": ["specific action 1", "specific action 2"],
  "caregiver_alert_level": "one of: none, low, medium, high, urgent"
}}

Be empathetic, specific, and actionable. Remember this is about understanding and supporting someone's needs."""

        return prompt
    
    def predict_with_claude(self, patterns, model="claude-sonnet-4-20250514"):
        """
        Get intent prediction from Claude API
        """
        if self.client is None:
            return {
                'error': 'Claude API not available',
                'fallback': 'Install anthropic package and set API key'
            }
        
        prompt = self.build_claude_prompt(patterns)
        
        try:
            message = self.client.messages.create(
                model=model,
                max_tokens=1500,
                temperature=0.7,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Parse Claude's response
            response_text = message.content[0].text
            
            # Try to extract JSON
            try:
                # Find JSON in response
                start = response_text.find('{')
                end = response_text.rfind('}') + 1
                json_str = response_text[start:end]
                result = json.loads(json_str)
                
                return {
                    'success': True,
                    'intent': result.get('intent', 'Unknown'),
                    'intent_category': result.get('intent_category', 'neutral'),
                    'confidence': result.get('confidence', 0.5),
                    'reasoning': result.get('reasoning', ''),
                    'key_indicators': result.get('key_indicators', []),
                    'suggested_actions': result.get('suggested_actions', []),
                    'alert_level': result.get('caregiver_alert_level', 'low'),
                    'raw_response': response_text
                }
            except json.JSONDecodeError:
                # If JSON parsing fails, return raw text
                return {
                    'success': True,
                    'intent': 'See reasoning',
                    'reasoning': response_text,
                    'confidence': 0.7,
                    'raw_response': response_text
                }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'fallback': 'API call failed'
            }
    
    def predict_intent(self, window_size=90, use_claude=True):
        """
        Main prediction function
        
        Args:
            window_size: Number of recent frames to analyze
            use_claude: If True, uses Claude API; if False, uses rule-based fallback
        
        Returns:
            Dictionary with prediction results
        """
        patterns = self.analyze_recent_window(window_size)
        
        if patterns is None:
            return {
                'success': False,
                'error': 'Insufficient data',
                'message': 'Not enough log entries collected yet'
            }
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if use_claude and self.client:
            # Use Claude API
            result = self.predict_with_claude(patterns)
            result['patterns'] = patterns
            result['timestamp'] = timestamp
            result['method'] = 'claude_api'
            return result
        else:
            # Fallback to rule-based
            return self._rule_based_fallback(patterns, timestamp)
    
    def _rule_based_fallback(self, patterns, timestamp):
        """Simple rule-based prediction as fallback"""
        intent_category = "neutral"
        intent = "Person appears calm"
        confidence = 0.6
        alert_level = "none"
        actions = ["Continue monitoring"]
        
        # Check for distress
        if patterns['stress_emotions_pct'] > 50 and patterns['stimming_frequency_pct'] > 40:
            intent_category = "distress"
            intent = "Person appears distressed and using stimming to cope"
            confidence = 0.85
            alert_level = "high"
            actions = [
                "Check for sources of discomfort",
                "Offer quiet space",
                "Provide sensory comfort items"
            ]
        
        # Check for sensory overload
        elif patterns['overstimulating_pct'] > 50 and patterns['stimming_frequency_pct'] > 30:
            intent_category = "sensory_overload"
            intent = "Person is overwhelmed by sensory input"
            confidence = 0.80
            alert_level = "medium"
            actions = [
                "Reduce environmental stimuli (dim lights, lower noise)",
                "Offer noise-canceling headphones or sunglasses",
                "Provide a quiet retreat space"
            ]
        
        # Check for need for break
        elif patterns['gaze_aversion_frequency_pct'] > 60:
            intent_category = "needs_break"
            intent = "Person needs a break from social interaction"
            confidence = 0.75
            alert_level = "low"
            actions = [
                "Reduce social demands",
                "Offer independent activity time"
            ]
        
        # Positive self-regulation
        elif patterns['stimming_frequency_pct'] > 30 and patterns['stress_emotions_pct'] < 20:
            intent_category = "self_regulation"
            intent = "Person is using stimming for self-regulation (positive)"
            confidence = 0.70
            alert_level = "none"
            actions = [
                "Allow continued stimming",
                "Maintain current environment"
            ]
        
        return {
            'success': True,
            'method': 'rule_based',
            'intent': intent,
            'intent_category': intent_category,
            'confidence': confidence,
            'alert_level': alert_level,
            'suggested_actions': actions,
            'patterns': patterns,
            'timestamp': timestamp
        }
    
    def continuous_monitoring(self, interval=5, use_claude=True):
        """
        Continuously monitor and predict intent
        
        Args:
            interval: Seconds between predictions
            use_claude: Whether to use Claude API
        """
        print(f"\n{'='*70}")
        print("🤖 INTENT PREDICTION SYSTEM - CONTINUOUS MONITORING")
        print(f"{'='*70}")
        print(f"📊 Update interval: {interval} seconds")
        print(f"🧠 Method: {'Claude API' if (use_claude and self.client) else 'Rule-based'}")
        print("📌 Press Ctrl+C to stop\n")
        
        try:
            while True:
                # Reload CSV
                try:
                    self.df = pd.read_csv("context_monitor_log.csv")
                except:
                    print("⏳ Waiting for log file...")
                    time.sleep(interval)
                    continue
                
                # Make prediction
                result = self.predict_intent(window_size=90, use_claude=use_claude)
                
                if not result.get('success', False):
                    print(f"⚠️ {result.get('error', 'Unknown error')}")
                    time.sleep(interval)
                    continue
                
                # Display results
                print(f"\n{'='*70}")
                print(f"🕐 {result['timestamp']} | Method: {result.get('method', 'unknown')}")
                print(f"{'='*70}")
                
                # Alert level indicator
                alert_emoji = {
                    'none': '🟢',
                    'low': '🟡',
                    'medium': '🟠',
                    'high': '🔴',
                    'urgent': '🚨'
                }
                alert = result.get('alert_level', 'none')
                print(f"{alert_emoji.get(alert, '⚪')} Alert Level: {alert.upper()}")
                print()
                
                print(f"🎯 Intent: {result.get('intent', 'Unknown')}")
                print(f"📂 Category: {result.get('intent_category', 'neutral')}")
                print(f"📊 Confidence: {result.get('confidence', 0)*100:.1f}%")
                
                if 'reasoning' in result and result['reasoning']:
                    print(f"\n💭 Reasoning:")
                    print(f"   {result['reasoning'][:200]}...")
                
                if 'key_indicators' in result and result['key_indicators']:
                    print(f"\n🔑 Key Indicators:")
                    for indicator in result['key_indicators']:
                        print(f"   • {indicator}")
                
                if 'suggested_actions' in result and result['suggested_actions']:
                    print(f"\n✅ Suggested Actions:")
                    for i, action in enumerate(result['suggested_actions'], 1):
                        print(f"   {i}. {action}")
                
                print(f"{'='*70}\n")
                
                time.sleep(interval)
        
        except KeyboardInterrupt:
            print("\n\n👋 Monitoring stopped gracefully\n")


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    import sys
    import os
    
    # Check for API key
    api_key = os.getenv("claudeapikey")
    
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        # Continuous monitoring mode
        use_claude = (api_key is not None and CLAUDE_AVAILABLE)
        
        if not use_claude:
            print("\n⚠️ Claude API not available - using rule-based fallback")
            print("To use Claude API:")
            print("  1. Install: pip install anthropic")
            print("  2. Set: export ANTHROPIC_API_KEY='your-key-here'\n")
        
        predictor = ClaudeIntentPredictor(api_key=api_key)
        predictor.continuous_monitoring(interval=5, use_claude=use_claude)
    
    else:
        # Single prediction mode
        print("\n" + "="*70)
        print("🤖 INTENT PREDICTION SYSTEM")
        print("="*70 + "\n")
        
        predictor = ClaudeIntentPredictor(api_key=api_key)
        
        if predictor.df is not None:
            use_claude = (api_key is not None and CLAUDE_AVAILABLE)
            result = predictor.predict_intent(use_claude=use_claude)
            
            if result.get('success'):
                print(f"🎯 Intent: {result['intent']}")
                print(f"📂 Category: {result.get('intent_category', 'N/A')}")
                print(f"📊 Confidence: {result.get('confidence', 0)*100:.1f}%")
                print(f"🚨 Alert Level: {result.get('alert_level', 'none')}")
                
                if 'reasoning' in result:
                    print(f"\n💭 Reasoning:\n{result['reasoning']}")
                
                if 'suggested_actions' in result:
                    print(f"\n✅ Suggested Actions:")
                    for i, action in enumerate(result['suggested_actions'], 1):
                        print(f"   {i}. {action}")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")
        
        print("\n" + "="*70)
        print("💡 To run continuous monitoring:")
        print("   python claude_intent_predictor.py monitor")
        print("="*70 + "\n")