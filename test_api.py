import requests
import json

def test_api():
    """Test the sentiment analysis API"""
    base_url = "http://localhost:5000"
    
    # Test cases
    test_cases = [
        "This movie is absolutely fantastic!",
        "I hate this product, it's terrible",
        "The service was okay, nothing special",
        "Amazing experience, highly recommend!",
        "Worst purchase ever, complete waste of money"
    ]
    
    print("=== TESTING SENTIMENT ANALYSIS API ===\n")
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Health Check: {response.json()}")
    except:
        print("❌ Server not running. Start with: python app.py")
        return
    
    print("\n=== SENTIMENT PREDICTIONS ===")
    
    # Test predictions
    for text in test_cases:
        try:
            response = requests.post(f"{base_url}/predict", 
                                   json={"text": text})
            
            if response.status_code == 200:
                result = response.json()
                sentiment = result['sentiment'].upper()
                confidence = result['confidence']
                
                # Emoji mapping
                emoji = {"POSITIVE": "😊", "NEGATIVE": "😞", "NEUTRAL": "😐"}
                
                print(f"{emoji.get(sentiment, '🤔')} {sentiment} ({confidence}%)")
                print(f"   Text: \"{text}\"")
                print()
            else:
                print(f"❌ Error: {response.json()}")
                
        except Exception as e:
            print(f"❌ Request failed: {e}")

if __name__ == "__main__":
    test_api()