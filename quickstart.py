#!/usr/bin/env python3
"""
Quick Start Script for Context-Intent Prediction System
Helps users get started quickly with automated setup checks
"""

import sys
import subprocess
import os

def print_header(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")

def check_python_version():
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_dependencies():
    print_header("Installing Dependencies")
    
    try:
        print("📦 Installing required packages...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ All dependencies installed successfully")
            return True
        else:
            print(f"⚠️ Installation issues: {result.stderr}")
            return False
    
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def check_camera():
    print_header("Checking Camera")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            print("✅ Camera is available")
            cap.release()
            return True
        else:
            print("❌ Camera not accessible")
            print("\n💡 Troubleshooting:")
            print("   - Check if camera is connected")
            print("   - Close other applications using the camera")
            print("   - Try a different camera index (1, 2, etc.)")
            return False
    
    except ImportError:
        print("⚠️ OpenCV not installed yet - will be checked after installation")
        return True
    except Exception as e:
        print(f"❌ Error checking camera: {e}")
        return False

def check_microphone():
    print_header("Checking Microphone")
    
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        
        if input_devices:
            print("✅ Microphone is available")
            print(f"\nFound {len(input_devices)} input device(s):")
            for i, device in enumerate(input_devices, 1):
                print(f"   {i}. {device['name']}")
            return True
        else:
            print("❌ No microphone detected")
            print("\n💡 Troubleshooting:")
            print("   - Check if microphone is connected")
            print("   - Check system audio settings")
            return False
    
    except ImportError:
        print("⚠️ sounddevice not installed yet - will be checked after installation")
        return True
    except Exception as e:
        print(f"❌ Error checking microphone: {e}")
        return False

def check_api_key():
    print_header("Checking Claude API Key (Optional)")
    
    api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if api_key:
        print("✅ Claude API key found")
        print("   You can use Gen AI intent prediction")
        return True
    else:
        print("⚠️ No Claude API key found")
        print("\n💡 To use Gen AI predictions:")
        print("   1. Get API key from: https://console.anthropic.com/")
        print("   2. Set environment variable:")
        print("      export ANTHROPIC_API_KEY='your-key-here'")
        print("\n   You can still use rule-based predictions without API key")
        return False

def show_next_steps(has_api):
    print_header("🚀 Setup Complete - Next Steps")
    
    print("1️⃣  Start data collection:")
    print("   python multimodal_context_monitor.py")
    print("   (Run for 30-60 seconds, press 'q' to stop)\n")
    
    print("2️⃣  Get intent predictions:")
    if has_api:
        print("   python claude_intent_predictor.py monitor")
        print("   (Uses Gen AI for sophisticated analysis)\n")
    else:
        print("   python intent_predictor.py monitor")
        print("   (Uses rule-based prediction - no API needed)\n")
    
    print("3️⃣  Analyze collected data:")
    print("   python log_analyzer.py\n")
    
    print("📚 For more information:")
    print("   - Read README.md for detailed documentation")
    print("   - Read IMPLEMENTATION_GUIDE.md for technical details")
    print("   - Check requirements.txt for dependencies\n")
    
    print("💡 Quick test:")
    print("   python multimodal_context_monitor.py")

def main():
    print("\n" + "="*70)
    print("  🤖 Context-Intent Prediction System - Quick Start")
    print("="*70)
    
    # Step 1: Check Python version
    if not check_python_version():
        print("\n❌ Setup failed - please upgrade Python")
        sys.exit(1)
    
    # Step 2: Install dependencies
    install_choice = input("\n📦 Install dependencies now? (y/n): ").lower()
    if install_choice == 'y':
        if not install_dependencies():
            print("\n⚠️ Some dependencies may not have installed correctly")
            print("   You can try installing manually:")
            print("   pip install -r requirements.txt")
    else:
        print("\n⏭️  Skipping dependency installation")
        print("   Remember to install later with: pip install -r requirements.txt")
    
    # Step 3: Check hardware
    camera_ok = check_camera()
    mic_ok = check_microphone()
    
    if not camera_ok or not mic_ok:
        print("\n⚠️ Hardware issues detected")
        print("   System may not work properly without camera and microphone")
        proceed = input("\nContinue anyway? (y/n): ").lower()
        if proceed != 'y':
            print("\n👋 Setup cancelled")
            sys.exit(0)
    
    # Step 4: Check API key
    has_api = check_api_key()
    
    # Step 5: Show next steps
    show_next_steps(has_api)
    
    print("="*70)
    print("✅ Quick start completed successfully!")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Setup interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("   Please report this issue")
        sys.exit(1)