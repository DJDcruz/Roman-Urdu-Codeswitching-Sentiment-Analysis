import json
import os
from functools import lru_cache
from typing import List, Dict, Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "xlm-roberta-base")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./model/checkpoint-14645")
NUM_LABELS = int(os.getenv("NUM_LABELS", "3"))
DEFAULT_LABEL_MAP = {"0": "negative", "1": "neutral", "2": "positive"}
LABEL_MAP = json.loads(os.getenv("LABEL_MAP_JSON", json.dumps(DEFAULT_LABEL_MAP)))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(
    title="Sentiment Analysis API",
    description="FastAPI deployment for a LoRA fine-tuned xlm-roberta-base sentiment model.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, description="List of texts to classify")


def _normalize_label_map(raw_map: Dict[str, str]) -> Dict[int, str]:
    normalized = {}
    for key, value in raw_map.items():
        normalized[int(key)] = value
    return normalized


@lru_cache(maxsize=1)
def load_assets():
    if not os.path.exists(ADAPTER_PATH):
        raise FileNotFoundError(
            f"Adapter path not found: {ADAPTER_PATH}. Put the LoRA checkpoint there or set ADAPTER_PATH."
        )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=NUM_LABELS,
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model = model.to(DEVICE)
    model.eval()

    label_map = _normalize_label_map(LABEL_MAP)
    return tokenizer, model, label_map


def predict_one(text: str) -> Dict[str, Any]:
    tokenizer, model, label_map = load_assets()

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        pred_id = int(torch.argmax(probs).item())

    probabilities = {label_map.get(i, f"LABEL_{i}"): round(float(probs[i].item()), 6) for i in range(probs.shape[0])}

    return {
        "text": text,
        "label_id": pred_id,
        "label": label_map.get(pred_id, f"LABEL_{pred_id}"),
        "confidence": round(float(probs[pred_id].item()), 6),
        "probabilities": probabilities,
    }


@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API is running.",
        "base_model": BASE_MODEL_NAME,
        "adapter_path": ADAPTER_PATH,
        "device": DEVICE,
    }


@app.get("/health")
def health():
    try:
        _, _, label_map = load_assets()
        return {
            "status": "ok",
            "device": DEVICE,
            "num_labels": len(label_map),
            "labels": label_map,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        return predict_one(request.text.strip())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch")
def predict_batch(request: BatchPredictRequest):
    try:
        cleaned = [t.strip() for t in request.texts if t and t.strip()]
        if not cleaned:
            raise HTTPException(status_code=400, detail="No valid text inputs provided.")
        return {"results": [predict_one(text) for text in cleaned]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
