"""Spam Guard FastAPI backend for a static Vercel frontend.

Frontend files live in ./public and are served by Vercel's static CDN.
For local development, this app also mounts ./public at the root path.

Place freshly trained artifacts in ./models before enabling inference:
  vectorizer.joblib, naive_bayes.joblib,
  logistic_regression.joblib, mlp.joblib
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from preprocessing import clean_text
from settings import MODEL_DESCRIPTIONS, MODEL_TITLES, SPAM_DECISION_LEVEL

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
BUNDLED_METRICS_PATH = PUBLIC_DIR / "data" / "evaluation_metrics.json"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("spam_guard")

app = FastAPI(
    title="Spam Guard API",
    version="1.0.0",
    description="Inference and evaluation API for the Spam Guard NNML project.",
)


class PredictionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    model: Literal["naive_bayes", "logistic_regression", "mlp"]


class PredictionResponse(BaseModel):
    prediction: Literal["SPAM", "HAM"]
    spam_probability: float
    ham_probability: float
    model_key: str
    model_name: str
    explanation: str
    characters: int
    words: int


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[object, dict[str, object]]:
    """Load only trusted joblib artifacts once per serverless instance."""
    vectorizer_path = MODELS_DIR / "vectorizer.joblib"
    required = {
        "naive_bayes": MODELS_DIR / "naive_bayes.joblib",
        "logistic_regression": MODELS_DIR / "logistic_regression.joblib",
        "mlp": MODELS_DIR / "mlp.joblib",
    }
    missing = [str(path.relative_to(BASE_DIR)) for path in [vectorizer_path, *required.values()] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained model artifacts are not installed. Missing: " + ", ".join(missing)
        )

    vectorizer = joblib.load(vectorizer_path)
    models = {key: joblib.load(path) for key, path in required.items()}
    return vectorizer, models


def _read_metrics_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read metrics file %s: %s", path, error)
        return None


def _public_metrics_payload(raw: dict | None) -> dict:
    """Return safe display metrics, excluding backend decision-policy settings."""
    if not raw:
        return {
            "available": False,
            "source": "No evaluation report found",
            "dataset": {},
            "models": {},
        }

    allowed_model_fields = (
        "accuracy",
        "spam_precision",
        "spam_recall",
        "spam_f1",
        "confusion_matrix",
        "training_iterations",
        "best_validation_score",
    )
    clean_models: dict[str, dict] = {}
    source_models = raw.get("models", {})
    if isinstance(source_models, dict):
        for key, model_data in source_models.items():
            if key not in MODEL_TITLES or not isinstance(model_data, dict):
                continue
            clean_models[key] = {
                field: model_data[field]
                for field in allowed_model_fields
                if field in model_data
            }

    return {
        "available": bool(clean_models),
        "source": raw.get("report_source", "Latest saved local evaluation report"),
        "evaluation_date": raw.get("evaluation_date", "2026-12-02"),
        "dataset": {
            "total_messages": raw.get("dataset_rows", raw.get("total_messages", 5572)),
            "ham_messages": raw.get("ham_messages", 4825),
            "spam_messages": raw.get("spam_messages", 747),
            "training_messages": raw.get("training_rows", 4457),
            "testing_messages": raw.get("testing_rows", 1115),
            "tfidf_features": raw.get("tfidf_max_features", 5000),
            "test_ham": raw.get("test_ham", 966),
            "test_spam": raw.get("test_spam", 149),
        },
        "training_parameters": raw.get("training_parameters", {}),
        "mlp_configuration": raw.get("mlp_configuration", {}),
        "models": clean_models,
    }


def _find_metrics() -> dict | None:
    # Prefer the most recent evaluation produced by classifier.py.
    return _read_metrics_file(METRICS_PATH) or _read_metrics_file(BUNDLED_METRICS_PATH)


@app.get("/api/health")
def health() -> dict:
    """Report API health and whether real trained model artifacts are present."""
    artifact_files = [
        MODELS_DIR / "vectorizer.joblib",
        MODELS_DIR / "naive_bayes.joblib",
        MODELS_DIR / "logistic_regression.joblib",
        MODELS_DIR / "mlp.joblib",
    ]
    ready = all(path.exists() for path in artifact_files)
    return {
        "status": "ok",
        "service": "Spam Guard API",
        "models_ready": ready,
        "available_models": list(MODEL_TITLES) if ready else [],
        "runtime_python": os.sys.version.split()[0],
        "runtime_scikit_learn": sklearn.__version__,
    }


@app.get("/api/metrics")
def metrics() -> dict:
    """Return evaluation results for About and Model Comparison sections."""
    payload = _public_metrics_payload(_find_metrics())
    return payload


@app.get("/api/models")
def models() -> dict:
    return {
        "models": [
            {"key": key, "name": MODEL_TITLES[key], "description": MODEL_DESCRIPTIONS[key]}
            for key in MODEL_TITLES
        ]
    }


@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please enter a message to analyse.")

    try:
        vectorizer, model_bundle = load_model_bundle()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:  # artifact version or deserialization issue
        logger.exception("Model loading failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "The model artifacts could not be loaded. Retrain them using the Python and "
                "scikit-learn versions specified in DEPLOYMENT.md."
            ),
        ) from error

    model = model_bundle.get(request.model)
    if model is None:
        raise HTTPException(status_code=404, detail="The selected model is not available.")
    if not hasattr(model, "predict_proba"):
        raise HTTPException(status_code=500, detail="The selected model does not support probabilities.")

    try:
        cleaned = clean_text(message)
        features = vectorizer.transform([cleaned])
        probabilities = model.predict_proba(features)[0]
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError("The loaded model does not contain spam label 1.")
        spam_probability = float(probabilities[classes.index(1)])
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="The model could not analyse this message.") from error

    is_spam = spam_probability >= SPAM_DECISION_LEVEL
    prediction = "SPAM" if is_spam else "HAM"
    explanation = (
        "The selected model found text patterns associated with spam. Treat unexpected links and requests cautiously."
        if is_spam
        else "The selected model found fewer spam-associated patterns. This result does not guarantee that the message is safe."
    )

    return PredictionResponse(
        prediction=prediction,
        spam_probability=round(spam_probability, 6),
        ham_probability=round(1.0 - spam_probability, 6),
        model_key=request.model,
        model_name=MODEL_TITLES[request.model],
        explanation=explanation,
        characters=len(message),
        words=len(message.split()),
    )


@app.get("/api")
def api_root() -> dict:
    return {"message": "Spam Guard API is running.", "docs": "/docs", "health": "/api/health"}


# Locally, Uvicorn serves the static site from this same app. On Vercel, files
# in public/ are served by Vercel's CDN; no StaticFiles mount is needed there.
if not os.getenv("VERCEL") and PUBLIC_DIR.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="frontend")
