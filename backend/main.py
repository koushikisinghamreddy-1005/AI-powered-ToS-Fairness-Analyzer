from fastapi import FastAPI
from pydantic import BaseModel
from inference import analyze_text

app = FastAPI(title="ToS Fairness Analyzer API")

class ToSRequest(BaseModel):
    text: str

@app.post("/analyze")
def analyze(req: ToSRequest):
    return analyze_text(req.text)
