import os
import joblib
import torch
from transformers import AutoModel, AutoTokenizer
import numpy as np

MODEL_DIR = "backend/saved_model"

bert = AutoModel.from_pretrained(os.path.join(MODEL_DIR, "legalbert"))
tokenizer = AutoTokenizer.from_pretrained(os.path.join(MODEL_DIR, "legalbert"))
svm = joblib.load(os.path.join(MODEL_DIR, "svm_pipeline.pkl"))
thresholds = joblib.load(os.path.join(MODEL_DIR, "thresholds.pkl"))

def analyze_text(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = bert(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :].numpy()

    probs = svm.predict_proba(embedding)[0]
    predictions = (probs > thresholds).tolist()

    return {
        "probabilities": probs.tolist(),
        "predictions": predictions
    }
