import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Sample test dataset (in real scenario, use larger datasets like IMDB)
test_data = [
    ("This movie is absolutely fantastic!", "positive"),
    ("I love this product, highly recommend!", "positive"),
    ("Amazing service and great quality", "positive"),
    ("This is terrible, worst experience ever", "negative"),
    ("Completely disappointed with this purchase", "negative"),
    ("Poor quality and bad customer service", "negative"),
    ("It's okay, nothing special", "neutral"),
    ("Average product, could be better", "neutral"),
    ("Not bad but not great either", "neutral"),
    ("Excellent work and outstanding results!", "positive"),
    ("Horrible experience, would not recommend", "negative"),
    ("The product works as expected", "neutral"),
    ("Brilliant idea and perfect execution", "positive"),
    ("Waste of money and time", "negative"),
    ("Decent quality for the price", "neutral")
]

def evaluate_model():
    """Evaluate the BERT model performance"""
    MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    
    predictions = []
    true_labels = []
    
    for text, true_label in test_data:
        # Predict sentiment
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_class = torch.argmax(outputs.logits).item()
        
        # Map prediction to sentiment
        if predicted_class <= 1:
            pred_sentiment = "negative"
        elif predicted_class >= 3:
            pred_sentiment = "positive"
        else:
            pred_sentiment = "neutral"
        
        predictions.append(pred_sentiment)
        true_labels.append(true_label)
    
    # Calculate accuracy
    accuracy = accuracy_score(true_labels, predictions)
    
    print("=== SENTIMENT ANALYSIS MODEL EVALUATION ===")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions))
    
    # Show predictions vs actual
    print("\nPredictions vs Actual:")
    for i, (text, true_label) in enumerate(test_data):
        pred = predictions[i]
        status = "✓" if pred == true_label else "✗"
        print(f"{status} '{text[:50]}...' | Predicted: {pred} | Actual: {true_label}")
    
    return accuracy

if __name__ == "__main__":
    accuracy = evaluate_model()
    print(f"\nModel achieves {accuracy:.1%} accuracy on test dataset!")