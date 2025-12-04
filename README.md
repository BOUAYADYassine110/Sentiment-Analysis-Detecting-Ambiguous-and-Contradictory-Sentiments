# Sentiment Analysis: Detecting Ambiguous and Contradictory Sentiments

A sophisticated emotion analysis system that detects not just basic sentiments, but also identifies **ambiguous** and **contradictory** emotional states in text using advanced machine learning techniques.

## 🎯 Features

- **Multi-emotion Detection**: Identifies 28 different emotions including joy, anger, confusion, love, fear, and more
- **Contradiction Detection**: Spots contradictory emotional pairs (e.g., love + anger, joy + sadness)
- **Ambiguity Analysis**: Identifies unclear or mixed emotional states
- **Real-time Analysis**: Instant emotion classification with confidence scores
- **Interactive Web Interface**: Modern React-based UI with Material-UI components
- **RESTful API**: Flask backend for easy integration

## 🧠 How It Works

The system uses a fine-tuned **XLM-RoBERTa** model to:

1. **Classify Emotions**: Detects multiple emotions simultaneously from input text
2. **Detect Contradictions**: Identifies conflicting emotional pairs like:
   - Love ↔ Anger
   - Joy ↔ Sadness  
   - Optimism ↔ Grief
   - Excitement ↔ Fear
3. **Identify Ambiguity**: Recognizes unclear emotional states through:
   - Neutral emotions (confusion, curiosity)
   - Mixed positive/negative emotions
4. **Categorize Sentiment**: Classifies overall sentiment as:
   - **Clear**: Consistent emotional tone
   - **Ambiguous**: Mixed or unclear emotions
   - **Contradictory**: Conflicting emotions detected

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Node.js 16+
- Pre-trained XLM-RoBERTa emotion model

### Backend Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/BOUAYADYassine110/Sentiment-Analysis-Detecting-Ambiguous-and-Contradictory-Sentiments.git
   cd Sentiment-Analysis-Detecting-Ambiguous-and-Contradictory-Sentiments
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model files are present**
   ```
   xlm-roberta_emotion_model/
   ├── config.json
   ├── model.safetensors
   ├── sentencepiece.bpe.model
   ├── special_tokens_map.json
   └── tokenizer_config.json
   ```

4. **Start the Flask server**
   ```bash
   python app.py
   ```
   Server runs on `http://localhost:5000`

### Frontend Setup

1. **Install Node.js dependencies**
   ```bash
   npm install
   ```

2. **Start the development server**
   ```bash
   npm run dev
   ```
   Frontend runs on `http://localhost:5173`

### Command Line Usage

For quick testing without the web interface:
```bash
python predict.py
```

## 📊 API Reference

### POST `/analyze`

Analyzes text for emotions and sentiment classification.

**Request Body:**
```json
{
  "text": "I love this but I'm also really angry about it"
}
```

**Response:**
```json
{
  "sentiment": "Contradictory",
  "emotions": ["love", "anger"],
  "highest_confidence": 0.87
}
```

### GET `/health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

## 🎨 Web Interface

The React frontend provides:

- **Text Input**: Multi-line text area for analysis
- **Real-time Results**: Instant emotion detection
- **Visual Feedback**: Color-coded emotion chips
  - 🟢 Green: Positive emotions
  - 🔴 Red: Negative emotions  
  - 🔵 Blue: Neutral emotions
- **Confidence Scores**: Analysis confidence percentage
- **Error Handling**: User-friendly error messages

## 🔧 Technical Architecture

### Backend (Flask)
- **Framework**: Flask with CORS support
- **Model**: XLM-RoBERTa for sequence classification
- **Processing**: Multi-label emotion classification
- **Logic**: Custom contradiction and ambiguity detection

### Frontend (React)
- **Framework**: React 18 with Vite
- **UI Library**: Material-UI (MUI)
- **HTTP Client**: Axios
- **Styling**: Emotion CSS-in-JS

### Model Details
- **Base Model**: XLM-RoBERTa (Cross-lingual)
- **Task**: Multi-label emotion classification
- **Emotions**: 28 distinct emotional categories
- **Threshold**: 0.5 for emotion detection
- **Output**: Sigmoid activation for multi-label prediction

## 📈 Emotion Categories

### Positive Emotions
`admiration`, `joy`, `love`, `excitement`, `approval`, `optimism`, `pride`, `gratitude`

### Negative Emotions  
`anger`, `sadness`, `fear`, `disappointment`, `disgust`, `annoyance`, `remorse`, `grief`

### Neutral Emotions
`confusion`, `curiosity`, `realization`, `neutral`, `surprise`, `nervousness`

## 🔍 Example Analyses

| Input Text | Sentiment | Detected Emotions |
|------------|-----------|-------------------|
| "I absolutely love this movie!" | Clear | joy, love, admiration |
| "I'm not sure how I feel about this..." | Ambiguous | confusion, curiosity |
| "I love you but I hate what you did" | Contradictory | love, anger |
| "This is okay, I guess" | Ambiguous | neutral, approval |

## 🛠️ Development

### Project Structure
```
├── app.py                 # Flask API server
├── predict.py            # Command-line interface
├── requirements.txt      # Python dependencies
├── package.json         # Node.js dependencies
├── src/
│   ├── App.jsx         # Main React component
│   └── main.jsx        # React entry point
└── xlm-roberta_emotion_model/  # Pre-trained model files
```

### Building for Production

**Frontend:**
```bash
npm run build
```

**Backend:**
```bash
# Use production WSGI server
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Hugging Face Transformers** for the XLM-RoBERTa model
- **Material-UI** for the beautiful React components
- **Flask** for the lightweight web framework
- **Emotion datasets** used for model training

## 📧 Contact

For questions or suggestions, please open an issue or contact [bouayadyassine110@gmail.com](mailto:bouayadyassine110@gmail.com).

---

**Made with ❤️ for better emotion understanding**