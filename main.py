from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load sentiment-analysis pipeline
sentiment_analyzer = pipeline("sentiment-analysis")

class TextInput(BaseModel):
    text: str

@app.post("/detect-distress")
async def detect_distress(input: TextInput):
    result = sentiment_analyzer(input.text)[0]
    label = result['label']
    score = result['score']

    distress = label == "NEGATIVE" and score > 0.85

    nudge = None
    if distress:
        nudge = "It seems you might be going through a tough time. Consider reaching out to a friend or a professional."

    return {
        "distress_detected": distress,
        "sentiment": label,
        "confidence": score,
        "nudge": nudge
    }