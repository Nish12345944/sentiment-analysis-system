#!/usr/bin/env python3
"""
Test script for the enhanced sentiment analysis system
Tests multilingual support, emotion detection, and monitoring features
"""

import requests
import json
import time

BASE_URL = "http://localhost:5000"

def test_basic_sentiment():
    """Test basic sentiment analysis"""
    print("=== Testing Basic Sentiment Analysis ===")
    
    test_texts = [
        "I absolutely love this product! It's amazing!",
        "This is terrible, I hate it so much.",
        "It's okay, nothing special but not bad either.",
        "¡Me encanta este producto! Es increíble!",  # Spanish
        "J'adore ce produit! C'est incroyable!",     # French
        "Ich liebe dieses Produkt! Es ist unglaublich!"  # German
    ]
    
    for text in test_texts:
        response = requests.post(f"{BASE_URL}/predict", 
                               json={"text": text})
        if response.status_code == 200:
            result = response.json()
            print(f"Text: {text}")
            print(f"Sentiment: {result['sentiment']} ({result['confidence']}%)")
            print(f"Language: {result.get('language', 'N/A')}")
            print("-" * 50)
        else:
            print(f"Error: {response.text}")

def test_emotion_detection():
    """Test emotion detection feature"""
    print("\n=== Testing Emotion Detection ===")
    
    test_texts = [
        "I'm so excited about this new opportunity!",
        "I'm really angry about what happened today.",
        "I feel so sad and disappointed.",
        "This is absolutely terrifying!",
        "What a pleasant surprise this is!"
    ]
    
    for text in test_texts:
        response = requests.post(f"{BASE_URL}/predict", 
                               json={"text": text, "emotions": True})
        if response.status_code == 200:
            result = response.json()
            print(f"Text: {text}")
            print(f"Sentiment: {result['sentiment']} ({result['confidence']}%)")
            if 'emotions' in result:
                print("Top Emotions:")
                for emotion in result['emotions']:
                    print(f"  - {emotion['emotion']}: {emotion['confidence']}%")
            print("-" * 50)
        else:
            print(f"Error: {response.text}")

def test_monitoring_system():
    """Test social media monitoring system"""
    print("\n=== Testing Monitoring System ===")
    
    monitoring_data = [
        {"text": "Just bought this amazing product! #love", "source": "twitter"},
        {"text": "Worst customer service ever. Never buying again.", "source": "facebook"},
        {"text": "Pretty good quality for the price", "source": "review"},
        {"text": "Outstanding service! Highly recommend!", "source": "instagram"},
        {"text": "Meh, it's okay I guess. Nothing special.", "source": "twitter"}
    ]
    
    print("Adding monitoring data...")
    for data in monitoring_data:
        response = requests.post(f"{BASE_URL}/monitor", json=data)
        if response.status_code == 200:
            result = response.json()
            print(f"Added: {data['text'][:30]}... -> {result['sentiment']}")
        else:
            print(f"Error adding data: {response.text}")
        time.sleep(0.5)  # Small delay between requests
    
    # Retrieve monitoring data
    print("\nRetrieving monitoring data...")
    response = requests.get(f"{BASE_URL}/monitor-data")
    if response.status_code == 200:
        data = response.json()
        print(f"Total entries: {len(data)}")
        
        # Calculate statistics
        sentiments = [entry['sentiment'] for entry in data]
        positive = sentiments.count('positive')
        negative = sentiments.count('negative')
        neutral = sentiments.count('neutral')
        
        print(f"Positive: {positive}, Negative: {negative}, Neutral: {neutral}")
    else:
        print(f"Error retrieving data: {response.text}")

def test_multilingual_analysis():
    """Test multilingual sentiment analysis"""
    print("\n=== Testing Multilingual Analysis ===")
    
    multilingual_texts = [
        ("English", "This movie is absolutely fantastic!"),
        ("Spanish", "Esta película es absolutamente fantástica!"),
        ("French", "Ce film est absolument fantastique!"),
        ("German", "Dieser Film ist absolut fantastisch!"),
        ("Italian", "Questo film è assolutamente fantastico!"),
        ("Portuguese", "Este filme é absolutamente fantástico!")
    ]
    
    for language, text in multilingual_texts:
        response = requests.post(f"{BASE_URL}/predict", 
                               json={"text": text, "emotions": True})
        if response.status_code == 200:
            result = response.json()
            print(f"{language}: {text}")
            print(f"Detected Language: {result.get('language', 'N/A')}")
            print(f"Sentiment: {result['sentiment']} ({result['confidence']}%)")
            print("-" * 50)
        else:
            print(f"Error: {response.text}")

def test_health_check():
    """Test health check endpoint"""
    print("\n=== Testing Health Check ===")
    
    response = requests.get(f"{BASE_URL}/health")
    if response.status_code == 200:
        result = response.json()
        print(f"Health Status: {result['status']}")
    else:
        print(f"Health check failed: {response.text}")

def main():
    """Run all tests"""
    print("Starting Enhanced Sentiment Analysis System Tests")
    print("=" * 60)
    
    try:
        # Test health first
        test_health_check()
        
        # Run all tests
        test_basic_sentiment()
        test_emotion_detection()
        test_multilingual_analysis()
        test_monitoring_system()
        
        print("\n" + "=" * 60)
        print("All tests completed successfully!")
        print("\nTo view the monitoring dashboard, visit:")
        print(f"{BASE_URL}/dashboard")
        
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the server.")
        print("Make sure the Flask application is running on http://localhost:5000")
    except Exception as e:
        print(f"Error running tests: {e}")

if __name__ == "__main__":
    main()