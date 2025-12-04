import React, { useState } from 'react';
import {
  Container,
  TextField,
  Button,
  Paper,
  Typography,
  Box,
  Chip,
  CircularProgress,
  Alert
} from '@mui/material';
import axios from 'axios';

// Create axios instance with base URL and timeout
const api = axios.create({
  baseURL: 'http://localhost:5000',
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  }
});

function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleAnalyze = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    
    try {
      const response = await api.post('/analyze', { text });
      setResult(response.data);
    } catch (err) {
      console.error('Error details:', err);
      if (err.code === 'ERR_NETWORK') {
        setError('Cannot connect to the server. Please make sure the Flask server is running on port 5000.');
      } else {
        setError('An error occurred while analyzing the text. Please try again.');
      }
    } finally {
      setLoading(false);
    }
  };

  const getEmotionColor = (emotion) => {
    const positiveEmotions = new Set(["admiration", "joy", "love", "excitement", "approval", "optimism", "pride", "gratitude"]);
    const negativeEmotions = new Set(["anger", "sadness", "fear", "disappointment", "disgust", "annoyance", "remorse", "grief"]);
    
    if (positiveEmotions.has(emotion)) return '#4caf50';
    if (negativeEmotions.has(emotion)) return '#f44336';
    return '#2196f3';
  };

  return (
    <Container maxWidth="md" sx={{ py: 4 }}>
      <Typography variant="h4" component="h1" gutterBottom align="center">
        Emotion Analysis
      </Typography>
      
      <Paper elevation={3} sx={{ p: 3, mb: 3 }}>
        <TextField
          fullWidth
          multiline
          rows={4}
          variant="outlined"
          label="Enter text to analyze"
          value={text}
          onChange={(e) => setText(e.target.value)}
          sx={{ mb: 2 }}
        />
        
        <Button
          variant="contained"
          onClick={handleAnalyze}
          disabled={loading || !text.trim()}
          fullWidth
        >
          {loading ? <CircularProgress size={24} color="inherit" /> : 'Analyze'}
        </Button>
      </Paper>

      {error && (
        <Alert severity="error" sx={{ mb: 3 }}>
          {error}
        </Alert>
      )}

      {result && (
        <Paper elevation={3} sx={{ p: 3 }}>
          <Typography variant="h6" gutterBottom>
            Analysis Results
          </Typography>
          
          <Box sx={{ mb: 2 }}>
            <Typography variant="subtitle1" gutterBottom>
              Sentiment: {result.sentiment}
            </Typography>
            <Typography variant="subtitle1" gutterBottom>
              Confidence: {(result.highest_confidence * 100).toFixed(2)}%
            </Typography>
          </Box>

          <Typography variant="subtitle1" gutterBottom>
            Detected Emotions:
          </Typography>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
            {result.emotions.map((emotion) => (
              <Chip
                key={emotion}
                label={emotion}
                sx={{
                  backgroundColor: getEmotionColor(emotion),
                  color: 'white'
                }}
              />
            ))}
          </Box>
        </Paper>
      )}
    </Container>
  );
}

export default App;