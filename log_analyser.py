"""
Log Visualization and Analysis Tool
Generates insights and charts from collected multimodal data
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

class LogAnalyzer:
    """Analyze and visualize multimodal context logs"""
    
    def __init__(self, log_file="context_monitor_log.csv"):
        try:
            self.df = pd.read_csv(log_file)
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
            print(f"✅ Loaded {len(self.df)} log entries from {log_file}")
            print(f"📊 Duration: {self.df['elapsed_ms'].max() / 1000:.1f} seconds\n")
        except Exception as e:
            print(f"❌ Error loading logs: {e}")
            self.df = None
    
    def summary_statistics(self):
        """Generate summary statistics"""
        if self.df is None:
            return
        
        print("="*70)
        print("📊 SUMMARY STATISTICS")
        print("="*70 + "\n")
        
        # Emotional summary
        print("🎭 EMOTIONAL STATE:")
        emotion_counts = self.df['emotion'].value_counts()
        total = len(self.df)
        for emotion, count in emotion_counts.items():
            pct = (count / total) * 100
            bar = "█" * int(pct / 2)
            print(f"  {emotion:12s}: {bar:25s} {pct:5.1f}% ({count:4d} frames)")
        
        avg_confidence = self.df['emotion_confidence'].mean()
        print(f"\n  Average confidence: {avg_confidence:.3f}")
        
        # Behavioral summary
        print("\n🤸 BEHAVIORAL PATTERNS:")
        stimming_pct = (self.df['stimming_detected'].sum() / total) * 100
        hand_flap_pct = (self.df['hand_flapping'].sum() / total) * 100
        rocking_pct = (self.df['rocking'].sum() / total) * 100
        gaze_pct = (self.df['gaze_aversion'].sum() / total) * 100
        
        print(f"  Stimming detected:  {stimming_pct:5.1f}% of the time")
        print(f"  Hand flapping:      {hand_flap_pct:5.1f}% of the time")
        print(f"  Rocking:            {rocking_pct:5.1f}% of the time")
        print(f"  Gaze aversion:      {gaze_pct:5.1f}% of the time")
        
        avg_movement = self.df['movement_intensity'].mean()
        print(f"\n  Average movement intensity: {avg_movement:.3f}")
        
        posture_counts = self.df['posture'].value_counts()
        print(f"\n  Posture patterns:")
        for posture, count in posture_counts.items():
            pct = (count / total) * 100
            print(f"    {posture:12s}: {pct:5.1f}%")
        
        # Environmental summary
        print("\n🌍 ENVIRONMENTAL CONDITIONS:")
        avg_brightness = self.df['brightness'].mean()
        avg_noise = self.df['noise_db'].mean()
        print(f"  Average brightness: {avg_brightness:.1f} (comfortable: 80-180)")
        print(f"  Average noise:      {avg_noise:.1f} dB (comfortable: 35-65 dB)")
        
        sensory_counts = self.df['sensory_load'].value_counts()
        print(f"\n  Sensory load distribution:")
        for load, count in sensory_counts.items():
            pct = (count / total) * 100
            bar = "█" * int(pct / 2)
            print(f"    {load:18s}: {bar:20s} {pct:5.1f}%")
        
        print("\n" + "="*70 + "\n")
    
    def detect_episodes(self, min_duration_frames=30):
        """Detect significant behavioral episodes"""
        if self.df is None:
            return
        
        print("="*70)
        print("🔍 DETECTED EPISODES")
        print("="*70 + "\n")
        
        episodes = []
        
        # Detect stimming episodes
        self.df['stimming_changed'] = self.df['stimming_detected'].diff().fillna(0)
        stimming_start = None
        
        for idx, row in self.df.iterrows():
            if row['stimming_detected'] and stimming_start is None:
                stimming_start = idx
            elif not row['stimming_detected'] and stimming_start is not None:
                duration = idx - stimming_start
                if duration >= min_duration_frames:
                    episodes.append({
                        'type': 'Stimming Episode',
                        'start_frame': stimming_start,
                        'end_frame': idx,
                        'duration_seconds': duration / 30,
                        'start_time': self.df.loc[stimming_start, 'timestamp']
                    })
                stimming_start = None
        
        # Detect gaze aversion periods
        gaze_start = None
        for idx, row in self.df.iterrows():
            if row['gaze_aversion'] and gaze_start is None:
                gaze_start = idx
            elif not row['gaze_aversion'] and gaze_start is not None:
                duration = idx - gaze_start
                if duration >= min_duration_frames:
                    episodes.append({
                        'type': 'Prolonged Gaze Aversion',
                        'start_frame': gaze_start,
                        'end_frame': idx,
                        'duration_seconds': duration / 30,
                        'start_time': self.df.loc[gaze_start, 'timestamp']
                    })
                gaze_start = None
        
        # Detect sensory overload periods
        overload_start = None
        for idx, row in self.df.iterrows():
            if row['sensory_load'] in ['overstimulating', 'high'] and overload_start is None:
                overload_start = idx
            elif row['sensory_load'] not in ['overstimulating', 'high'] and overload_start is not None:
                duration = idx - overload_start
                if duration >= min_duration_frames:
                    episodes.append({
                        'type': 'Sensory Overload',
                        'start_frame': overload_start,
                        'end_frame': idx,
                        'duration_seconds': duration / 30,
                        'start_time': self.df.loc[overload_start, 'timestamp']
                    })
                overload_start = None
        
        if not episodes:
            print("No significant episodes detected.\n")
            return
        
        # Sort by start time
        episodes.sort(key=lambda x: x['start_frame'])
        
        for i, ep in enumerate(episodes, 1):
            print(f"{i}. {ep['type']}")
            print(f"   Started: {ep['start_time'].strftime('%H:%M:%S')}")
            print(f"   Duration: {ep['duration_seconds']:.1f} seconds")
            print(f"   Frames: {ep['start_frame']} to {ep['end_frame']}\n")
        
        print("="*70 + "\n")
    
    def correlations(self):
        """Analyze correlations between modalities"""
        if self.df is None:
            return
        
        print("="*70)
        print("🔗 CORRELATION ANALYSIS")
        print("="*70 + "\n")
        
        # Correlation between environment and behavior
        print("📊 Environmental Impact on Behavior:\n")
        
        # High brightness correlation with gaze aversion
        high_brightness = self.df[self.df['brightness'] > 180]
        if len(high_brightness) > 0:
            gaze_in_bright = (high_brightness['gaze_aversion'].sum() / len(high_brightness)) * 100
            gaze_overall = (self.df['gaze_aversion'].sum() / len(self.df)) * 100
            print(f"  Gaze aversion in bright light: {gaze_in_bright:.1f}%")
            print(f"  Gaze aversion overall:         {gaze_overall:.1f}%")
            if gaze_in_bright > gaze_overall * 1.2:
                print("  ⚠️  Brightness may be causing discomfort\n")
            else:
                print()
        
        # High noise correlation with stimming
        high_noise = self.df[self.df['noise_db'] > 65]
        if len(high_noise) > 0:
            stimming_in_noise = (high_noise['stimming_detected'].sum() / len(high_noise)) * 100
            stimming_overall = (self.df['stimming_detected'].sum() / len(self.df)) * 100
            print(f"  Stimming in loud environment: {stimming_in_noise:.1f}%")
            print(f"  Stimming overall:              {stimming_overall:.1f}%")
            if stimming_in_noise > stimming_overall * 1.2:
                print("  ⚠️  Noise may be triggering stimming behaviors\n")
            else:
                print()
        
        # Emotion and posture correlation
        print("📊 Emotional State and Posture:\n")
        for emotion in ['sad', 'angry', 'fear']:
            emotion_df = self.df[self.df['emotion'] == emotion]
            if len(emotion_df) > 10:
                slouching_pct = (emotion_df['posture'] == 'slouching').sum() / len(emotion_df) * 100
                print(f"  When feeling {emotion:8s}: {slouching_pct:.1f}% slouching")
        
        print("\n" + "="*70 + "\n")
    
    def recommendations(self):
        """Generate personalized recommendations"""
        if self.df is None:
            return
        
        print("="*70)
        print("💡 PERSONALIZED RECOMMENDATIONS")
        print("="*70 + "\n")
        
        recommendations = []
        
        # Environmental recommendations
        avg_brightness = self.df['brightness'].mean()
        avg_noise = self.df['noise_db'].mean()
        
        if avg_brightness > 180:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Environment',
                'issue': 'Excessive brightness',
                'action': f'Reduce ambient lighting. Average brightness is {avg_brightness:.0f} (comfortable: 80-180)'
            })
        elif avg_brightness < 60:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Environment',
                'issue': 'Low brightness',
                'action': f'Increase lighting. Average brightness is {avg_brightness:.0f} (comfortable: 80-180)'
            })
        
        if avg_noise > 65:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Environment',
                'issue': 'Excessive noise',
                'action': f'Reduce ambient noise. Average level is {avg_noise:.1f} dB (comfortable: 35-65 dB)'
            })
        
        # Behavioral recommendations
        stimming_pct = (self.df['stimming_detected'].sum() / len(self.df)) * 100
        if stimming_pct > 50:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Behavior',
                'issue': 'Frequent stimming',
                'action': f'Stimming detected {stimming_pct:.0f}% of time. Provide sensory tools (fidget items, weighted blanket)'
            })
        
        gaze_pct = (self.df['gaze_aversion'].sum() / len(self.df)) * 100
        if gaze_pct > 60:
            recommendations.append({
                'priority': 'LOW',
                'category': 'Interaction',
                'issue': 'Frequent gaze aversion',
                'action': f'Gaze aversion {gaze_pct:.0f}% of time. Reduce social demands, allow breaks'
            })
        
        # Emotional recommendations
        stress_emotions = self.df['emotion'].isin(['angry', 'fear', 'sad']).sum()
        stress_pct = (stress_emotions / len(self.df)) * 100
        if stress_pct > 40:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Emotional',
                'issue': 'Frequent stress emotions',
                'action': f'Stress emotions detected {stress_pct:.0f}% of time. Investigate stressors, provide comfort'
            })
        
        if not recommendations:
            print("✅ No major concerns detected. Continue current support strategies.\n")
            return
        
        # Sort by priority
        priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        recommendations.sort(key=lambda x: priority_order[x['priority']])
        
        for i, rec in enumerate(recommendations, 1):
            emoji = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟢'}[rec['priority']]
            print(f"{i}. {emoji} {rec['priority']} - {rec['category']}")
            print(f"   Issue: {rec['issue']}")
            print(f"   Action: {rec['action']}\n")
        
        print("="*70 + "\n")
    
    def generate_report(self):
        """Generate a complete analysis report"""
        print("\n" + "="*70)
        print("📋 MULTIMODAL CONTEXT ANALYSIS REPORT")
        print("="*70 + "\n")
        
        if self.df is None:
            print("❌ No data available for analysis\n")
            return
        
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Data file: context_monitor_log.csv")
        print(f"Total frames: {len(self.df)}")
        print(f"Duration: {self.df['elapsed_ms'].max() / 1000:.1f} seconds\n")
        
        self.summary_statistics()
        self.detect_episodes()
        self.correlations()
        self.recommendations()
        
        print("="*70)
        print("✅ Report generation complete")
        print("="*70 + "\n")


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    import sys
    
    log_file = "context_monitor_log.csv"
    
    if len(sys.argv) > 1:
        log_file = sys.argv[1]
    
    if not os.path.exists(log_file):
        print(f"❌ Log file not found: {log_file}")
        print("\n💡 First run: python multimodal_context_monitor.py")
        print("   Then run: python log_analyzer.py")
        sys.exit(1)
    
    analyzer = LogAnalyzer(log_file)
    
    if len(sys.argv) > 2 and sys.argv[2] == "quick":
        # Quick mode - just summary
        analyzer.summary_statistics()
    else:
        # Full report
        analyzer.generate_report()