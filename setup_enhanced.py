#!/usr/bin/env python3
"""
Setup script for Enhanced Sentiment Analysis System
Installs additional system dependencies for speech recognition
"""

import subprocess
import sys
import platform

def install_system_dependencies():
    """Install system-level dependencies for speech recognition"""
    system = platform.system().lower()
    
    print("Installing system dependencies for speech recognition...")
    
    if system == "windows":
        print("On Windows, PyAudio should install automatically with pip.")
        print("If you encounter issues, you may need to install Visual C++ Build Tools.")
        
    elif system == "darwin":  # macOS
        try:
            # Install portaudio for PyAudio
            subprocess.run(["brew", "install", "portaudio"], check=True)
            print("✓ Installed portaudio via Homebrew")
        except subprocess.CalledProcessError:
            print("⚠ Could not install portaudio. Please install Homebrew first:")
            print("  /bin/bash -c \"$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"")
            print("  Then run: brew install portaudio")
            
    elif system == "linux":
        try:
            # Try apt-get first (Ubuntu/Debian)
            subprocess.run(["sudo", "apt-get", "update"], check=True)
            subprocess.run(["sudo", "apt-get", "install", "-y", "portaudio19-dev", "python3-pyaudio"], check=True)
            print("✓ Installed portaudio via apt-get")
        except subprocess.CalledProcessError:
            try:
                # Try yum (CentOS/RHEL)
                subprocess.run(["sudo", "yum", "install", "-y", "portaudio-devel"], check=True)
                print("✓ Installed portaudio via yum")
            except subprocess.CalledProcessError:
                print("⚠ Could not install portaudio automatically.")
                print("Please install portaudio manually for your Linux distribution:")
                print("  Ubuntu/Debian: sudo apt-get install portaudio19-dev python3-pyaudio")
                print("  CentOS/RHEL: sudo yum install portaudio-devel")

def install_python_dependencies():
    """Install Python dependencies"""
    print("\nInstalling Python dependencies...")
    
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
        print("✓ Installed Python dependencies")
    except subprocess.CalledProcessError as e:
        print(f"⚠ Error installing Python dependencies: {e}")
        print("Please run manually: pip install -r requirements.txt")

def download_models():
    """Download required ML models"""
    print("\nDownloading ML models (this may take a few minutes)...")
    
    try:
        # Import to trigger model downloads
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
        
        print("Downloading BERT sentiment model...")
        tokenizer = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
        model = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
        print("✓ Downloaded BERT sentiment model")
        
        print("Downloading emotion detection model...")
        emotion_classifier = pipeline("text-classification", 
                                     model="j-hartmann/emotion-english-distilroberta-base", 
                                     return_all_scores=True)
        print("✓ Downloaded emotion detection model")
        
    except Exception as e:
        print(f"⚠ Error downloading models: {e}")
        print("Models will be downloaded automatically when the app starts.")

def main():
    """Main setup function"""
    print("Enhanced Sentiment Analysis System Setup")
    print("=" * 50)
    
    # Install system dependencies
    install_system_dependencies()
    
    # Install Python dependencies
    install_python_dependencies()
    
    # Download models
    download_models()
    
    print("\n" + "=" * 50)
    print("Setup completed!")
    print("\nTo start the application:")
    print("  python app.py")
    print("\nTo test the new features:")
    print("  python test_enhanced_features.py")
    print("\nAccess the application at: http://localhost:5000")
    print("Access the monitoring dashboard at: http://localhost:5000/dashboard")

if __name__ == "__main__":
    main()