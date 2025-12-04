from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification
import torch

# Load the trained emotion classification model and tokenizer
model_dir = "xlm-roberta_emotion_model"  # Update with your model directory
tokenizer = XLMRobertaTokenizer.from_pretrained(model_dir)
model = XLMRobertaForSequenceClassification.from_pretrained(model_dir)

# Define emotion labels from your dataset
emotion_labels = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

# Define emotion categories
positive_emotions = {"admiration", "joy", "love", "excitement", "approval", "optimism", "pride", "gratitude"}
negative_emotions = {"anger", "sadness", "fear", "disappointment", "disgust", "annoyance", "remorse", "grief"}
neutral_emotions = {"confusion", "curiosity", "realization", "neutral", "surprise","nervousness"}

# Define specific contradictory pairs (add more as needed)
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

def detect_contradiction(emotions):
    """Detect contradictory emotions like love vs. anger, joy vs. sadness, or confusion vs other emotions."""
    for emotion1, emotion2 in contradictory_pairs:
        if emotion1 in emotions and emotion2 in emotions:
            return True  # Contradictory emotions found
    return False

def analyze_text(text):
    """Analyze text to determine sentiment and emotions."""
    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    
    # Make prediction using the trained model
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Apply sigmoid activation to get probabilities (multi-label classification)
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    # Get emotions that surpass a threshold (e.g., 0.5 for significant emotions)
    threshold = 0.5
    predicted_emotions = [emotion_labels[i] for i in range(len(emotion_labels)) if probs[i] > threshold]

    # Check for contradiction
    contradiction = detect_contradiction(predicted_emotions)

    # Check for ambiguity based on conflicting emotional tones or neutral/confused emotions
    positive_detected = any(emotion in predicted_emotions for emotion in positive_emotions)
    negative_detected = any(emotion in predicted_emotions for emotion in negative_emotions)
    neutral_detected = any(emotion in predicted_emotions for emotion in neutral_emotions)

    # Ambiguity: If there are neutral or conflicting emotional tones like confusion, curiosity
    ambiguity = neutral_detected or (positive_detected and negative_detected)

    # Determine sentiment based on contradiction and ambiguity checks
    if contradiction:
        sentiment = "Contradictory"
    elif ambiguity:
        sentiment = "Ambiguous"
    else:
        sentiment = "Clear"

    return {
        "sentiment": sentiment,
        "emotions": predicted_emotions,
        "highest_confidence": max(probs)
    }

if __name__ == "__main__":
    print("Emotion and Sentiment Classification")
    print("-----------------------------------")
    
    while True:
        text = input("\nEnter text to analyze (or 'quit' to exit): ")
        if text.lower() == 'quit':
            break
            
        try:
            result = analyze_text(text)
            print("\nSentiment Analysis Result:")
            print(f"Sentiment: {result['sentiment']}")
            print(f"Highest Confidence: {result['highest_confidence']*100:.2f}%")
            print("\nPredicted Emotions:")
            for emotion in result['emotions']:
                print(emotion)
        except Exception as e:
            print(f"Error during analysis: {str(e)}")
