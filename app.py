from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import os
import logging
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
# Enable CORS for all routes and origins
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"]}})

# Initialize these as None first
tokenizer = None
model = None

def load_model():
    global tokenizer, model
    try:
        model_dir = "./xlm-roberta_emotion_model"
        
        # Check if model directory exists
        if not os.path.exists(model_dir):
            logger.error(f"Model directory '{model_dir}' not found!")
            return False, "Model directory not found. Please ensure the model is trained first."
            
        logger.info("Loading tokenizer...")
        tokenizer = XLMRobertaTokenizer.from_pretrained(model_dir)
        
        logger.info("Loading model...")
        model = XLMRobertaForSequenceClassification.from_pretrained(model_dir)
        
        logger.info("Model loaded successfully!")
        return True, None
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False, str(e)

# Define emotion labels and categories
emotion_labels = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

positive_emotions = {"admiration", "joy", "love", "excitement", "approval", "optimism", "pride", "gratitude"}
negative_emotions = {"anger", "sadness", "fear", "disappointment", "disgust", "annoyance", "remorse", "grief"}
neutral_emotions = {"confusion", "curiosity", "realization", "neutral", "surprise", "nervousness"}

def detect_contradiction(emotions):
    contradictory_pairs = [
        ("love", "anger"), ("joy", "sadness"), ("fear", "joy"),
        ("optimism", "grief"), ("excitement", "fear"), ("desire", "fear"),
        ("happiness", "grief"), ("approval", "disapproval"),
        ("confusion", "love"), ("confusion", "joy"), ("confusion", "anger"),
        ("love", "hate"), 
        ("gratitude", "grief"), 
        ("relief", "anxiety"), 
        ("admiration", "disappointment"),
        ("caring", "annoyance")
    ]
    for emotion1, emotion2 in contradictory_pairs:
        if emotion1 in emotions and emotion2 in emotions:
            return True
    return False

def analyze_text(text):
    if not tokenizer or not model:
        return None, "Model not loaded. Please try again later."
        
    try:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
        threshold = 0.5
        predicted_emotions = [emotion_labels[i] for i in range(len(emotion_labels)) if probs[i] > threshold]

        contradiction = detect_contradiction(predicted_emotions)
        positive_detected = any(emotion in predicted_emotions for emotion in positive_emotions)
        negative_detected = any(emotion in predicted_emotions for emotion in negative_emotions)
        neutral_detected = any(emotion in predicted_emotions for emotion in neutral_emotions)
        ambiguity = neutral_detected or (positive_detected and negative_detected)

        if contradiction:
            sentiment = "Contradictory"
        elif ambiguity:
            sentiment = "Ambiguous"
        else:
            sentiment = "Clear"

        return {
            "sentiment": sentiment,
            "emotions": predicted_emotions,
            "highest_confidence": float(max(probs))
        }, None
    except Exception as e:
        logger.error(f"Error analyzing text: {str(e)}")
        return None, str(e)

@app.route('/analyze', methods=['POST', 'OPTIONS'])
def analyze():
    if request.method == 'OPTIONS':
        return '', 204
        
    if not tokenizer or not model:
        success, error = load_model()
        if not success:
            return jsonify({"error": error}), 500
    
    data = request.get_json()
    text = data.get('text', '')
    
    try:
        result, error = analyze_text(text)
        if error:
            return jsonify({"error": error}), 500
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

if __name__ == '__main__':
    # Try to load the model on startup
    success, error = load_model()
    if not success:
        logger.warning(f"Failed to load model on startup: {error}")
        logger.warning("The server will start, but model will be loaded on first request")
    
    app.run(debug=True)