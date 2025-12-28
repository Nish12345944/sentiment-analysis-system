from flask import Flask, request, jsonify, render_template
from flask_socketio import SocketIO, emit
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import torch.nn.functional as F
import speech_recognition as sr
from langdetect import detect
import threading
import time
import requests
import json
import logging
import os
from datetime import datetime
from config import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sentiment_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
config_name = os.environ.get('FLASK_ENV', 'development')
app.config.from_object(config[config_name])

socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables for models
tokenizer = None
model = None
emotion_classifier = None
r = sr.Recognizer()

# Social media monitoring data
monitoring_data = []

def load_models():
    """Load ML models with error handling"""
    global tokenizer, model, emotion_classifier
    
    try:
        logger.info("Loading sentiment analysis model...")
        MODEL_NAME = app.config['SENTIMENT_MODEL']
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        logger.info("Sentiment model loaded successfully")
        
        logger.info("Loading emotion detection model...")
        emotion_classifier = pipeline(
            "text-classification", 
            model=app.config['EMOTION_MODEL'], 
            return_all_scores=True
        )
        logger.info("Emotion model loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise e

def predict_sentiment(text, detect_language=True):
    """Predict sentiment using BERT model with multilingual support"""
    try:
        if not tokenizer or not model:
            raise Exception("Models not loaded")
            
        # Detect language if requested
        language = None
        if detect_language:
            try:
                language = detect(text)
            except Exception as e:
                logger.warning(f"Language detection failed: {e}")
                language = 'unknown'
        
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = F.softmax(outputs.logits, dim=-1)
            
        confidence = torch.max(predictions).item()
        predicted_class = torch.argmax(predictions).item()
        
        # Map 5-class output to sentiment
        if predicted_class <= 1:
            sentiment = "negative"
        elif predicted_class >= 3:
            sentiment = "positive"
        else:
            sentiment = "neutral"
        
        logger.info(f"Predicted sentiment: {sentiment} with confidence: {confidence:.2%}")
        
        return {
            "sentiment": sentiment,
            "confidence": round(confidence * 100, 2),
            "raw_score": predicted_class + 1,
            "language": language
        }
    except Exception as e:
        logger.error(f"Error in sentiment prediction: {e}")
        return {"error": str(e)}

def detect_emotions(text):
    """Detect emotions in text"""
    try:
        if not emotion_classifier:
            raise Exception("Emotion model not loaded")
            
        emotions = emotion_classifier(text)
        # Get top 3 emotions
        top_emotions = sorted(emotions[0], key=lambda x: x['score'], reverse=True)[:3]
        
        result = {
            "emotions": [{
                "emotion": emotion['label'].lower(),
                "confidence": round(emotion['score'] * 100, 2)
            } for emotion in top_emotions]
        }
        
        logger.info(f"Detected emotions: {[e['emotion'] for e in result['emotions']]}")
        return result
        
    except Exception as e:
        logger.error(f"Error in emotion detection: {e}")
        return {"error": str(e)}

def speech_to_text(audio_data):
    """Convert speech to text"""
    try:
        text = r.recognize_google(audio_data)
        return {"text": text, "success": True}
    except sr.UnknownValueError:
        return {"error": "Could not understand audio", "success": False}
    except sr.RequestError as e:
        return {"error": f"Speech recognition error: {e}", "success": False}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')
        include_emotions = data.get('emotions', False)
        
        if not text.strip():
            return jsonify({"error": "Text cannot be empty"}), 400
        
        result = predict_sentiment(text)
        
        if include_emotions and 'error' not in result:
            emotion_result = detect_emotions(text)
            if 'error' not in emotion_result:
                result.update(emotion_result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/speech-analyze', methods=['POST'])
def speech_analyze():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400
        
        audio_file = request.files['audio']
        
        # Convert audio to text
        with sr.AudioFile(audio_file) as source:
            audio_data = r.record(source)
        
        speech_result = speech_to_text(audio_data)
        
        if not speech_result['success']:
            return jsonify(speech_result), 400
        
        # Analyze sentiment of transcribed text
        text = speech_result['text']
        sentiment_result = predict_sentiment(text)
        emotion_result = detect_emotions(text)
        
        result = {
            "transcribed_text": text,
            **sentiment_result,
            **emotion_result
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/monitor', methods=['POST'])
def add_monitoring_data():
    try:
        data = request.get_json()
        text = data.get('text', '')
        source = data.get('source', 'manual')
        
        if not text.strip():
            return jsonify({"error": "Text cannot be empty"}), 400
        
        # Analyze sentiment and emotions
        sentiment_result = predict_sentiment(text)
        emotion_result = detect_emotions(text)
        
        # Store monitoring data
        entry = {
            "id": len(monitoring_data) + 1,
            "text": text,
            "source": source,
            "timestamp": datetime.now().isoformat(),
            **sentiment_result,
            **emotion_result
        }
        
        monitoring_data.append(entry)
        
        # Emit to dashboard via WebSocket
        socketio.emit('new_data', entry)
        
        return jsonify(entry)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/monitor-data')
def get_monitoring_data():
    return jsonify(monitoring_data[-50:])  # Return last 50 entries

@app.route('/health')
def health():
    return jsonify({"status": "healthy"})

@socketio.on('connect')
def handle_connect():
    emit('connected', {'data': 'Connected to monitoring system'})

if __name__ == '__main__':
    # Load models on startup
    load_models()
    
    # Run the application
    host = app.config['HOST']
    port = app.config['PORT']
    debug = app.config['DEBUG']
    
    logger.info(f"Starting Sentiment Analysis System on {host}:{port}")
    logger.info(f"Debug mode: {debug}")
    
    socketio.run(app, debug=debug, host=host, port=port, allow_unsafe_werkzeug=True)