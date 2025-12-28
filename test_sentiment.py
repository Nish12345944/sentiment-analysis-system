import pytest
import json
from app import app, predict_sentiment, detect_emotions

@pytest.fixture
def client():
    """Create test client"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    """Test health check endpoint"""
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'

def test_predict_endpoint_positive(client):
    """Test prediction endpoint with positive text"""
    response = client.post('/predict', 
                          json={'text': 'This is amazing!'})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'sentiment' in data
    assert 'confidence' in data
    assert data['sentiment'] in ['positive', 'negative', 'neutral']

def test_predict_endpoint_negative(client):
    """Test prediction endpoint with negative text"""
    response = client.post('/predict', 
                          json={'text': 'This is terrible!'})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'sentiment' in data
    assert data['sentiment'] in ['positive', 'negative', 'neutral']

def test_predict_endpoint_with_emotions(client):
    """Test prediction endpoint with emotion detection"""
    response = client.post('/predict', 
                          json={'text': 'I love this!', 'emotions': True})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'sentiment' in data
    assert 'emotions' in data
    assert isinstance(data['emotions'], list)

def test_predict_endpoint_empty_text(client):
    """Test prediction endpoint with empty text"""
    response = client.post('/predict', json={'text': ''})
    assert response.status_code == 400
    data = json.loads(response.data)
    assert 'error' in data

def test_monitor_endpoint(client):
    """Test monitoring endpoint"""
    response = client.post('/monitor', 
                          json={'text': 'Great product!', 'source': 'twitter'})
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'sentiment' in data
    assert 'source' in data
    assert data['source'] == 'twitter'

def test_monitor_data_endpoint(client):
    """Test monitor data retrieval endpoint"""
    response = client.get('/monitor-data')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert isinstance(data, list)

def test_predict_sentiment_function():
    """Test the predict_sentiment function directly"""
    result = predict_sentiment("This is wonderful!")
    assert 'sentiment' in result
    assert 'confidence' in result
    assert 'language' in result
    assert result['sentiment'] in ['positive', 'negative', 'neutral']
    assert 0 <= result['confidence'] <= 100

def test_detect_emotions_function():
    """Test the detect_emotions function directly"""
    result = detect_emotions("I am so happy!")
    assert 'emotions' in result
    assert isinstance(result['emotions'], list)
    assert len(result['emotions']) > 0
    
    # Check emotion structure
    emotion = result['emotions'][0]
    assert 'emotion' in emotion
    assert 'confidence' in emotion
    assert 0 <= emotion['confidence'] <= 100

def test_home_page(client):
    """Test home page renders"""
    response = client.get('/')
    assert response.status_code == 200
    assert b'Sentiment Analysis System' in response.data

def test_dashboard_page(client):
    """Test dashboard page renders"""
    response = client.get('/dashboard')
    assert response.status_code == 200
    assert b'Social Media Monitoring Dashboard' in response.data

if __name__ == '__main__':
    pytest.main([__file__])