from contextlib import asynccontextmanager
from typing import Annotated, Literal

import logging
import os
import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, FiniteFloat

from ml.inference.preprocessor import CueInPreprocessor
from ml.inference.predictor import CueInPredictor


logger = logging.getLogger("cuein")


# =====================================================
# APPLICATION STARTUP
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\n" + "=" * 65)
    print("STARTING CUEIN BACKEND")
    print("=" * 65)

    app.state.preprocessor = CueInPreprocessor()
    model_choice = os.getenv("CUEIN_MODEL", "hybrid").strip().lower()

    if model_choice == "hybrid":
        from ml.inference.hybrid_predictor import CueInHybridPredictor
        app.state.predictor = CueInHybridPredictor()
    elif model_choice == "knn":
        app.state.predictor = CueInPredictor()
    else:
        raise ValueError("CUEIN_MODEL must be hybrid or knn.")

    app.state.model_choice = model_choice
    print(f"Active recognition model: {model_choice}")

    print("\nPreprocessing engine: READY")
    print("Prediction engine: READY")
    print("CueIn backend: READY\n")

    yield

    print("CueIn backend shutting down.")


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="CueIn API",
    description=(
        "Machine learning backend for the CueIn "
        "ASL Learning and Practice Assistant."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# =====================================================
# FRONTEND COMMUNICATION
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# =====================================================
# REQUEST SCHEMA
# =====================================================

LandmarkFrame = Annotated[
    list[FiniteFloat],
    Field(min_length=158, max_length=158)
]


class PredictionRequest(BaseModel):

    schema_version: Literal["1.0"] = "1.0"

    target_sign: Literal[
        "hello",
        "thank you",
        "please",
        "yes",
        "no"
    ]

    features: list[LandmarkFrame] = Field(
        min_length=5,
        max_length=600
    )

    timestamps_ms: list[FiniteFloat] = Field(
        min_length=5,
        max_length=600
    )

    width: int = Field(gt=0, le=7680)

    height: int = Field(gt=0, le=4320)


# =====================================================
# ROOT ENDPOINT
# =====================================================

@app.get("/")
def root():

    return {
        "application": "CueIn",
        "description": (
            "ASL Learning and Practice Assistant"
        ),
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs"
    }


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/health")
def health(request: Request):

    predictor = request.app.state.predictor

    return {
        "status": "healthy",
        "model_loaded": True,
        "preprocessor_ready": True,
        "model": (
            "Wrist-DTW Hybrid"
            if request.app.state.model_choice == "hybrid"
            else "KNN"
        ),
        "model_version": (
            "2.0-experimental"
            if request.app.state.model_choice == "hybrid"
            else "1.0"
        ),
        "margin_threshold": getattr(predictor, "minimum_margin", None),
        "supported_signs": predictor.class_names,
        "raw_features_per_frame": 158,
        "model_input_shape": [
            predictor.target_frames,
            predictor.feature_count
        ],
        "uncertainty_rejection": True,
        "distance_threshold": (
            predictor.maximum_distance
        ),
        "experimental": True
    }


# =====================================================
# SUPPORTED SIGNS
# =====================================================

@app.get("/api/signs")
def get_signs(request: Request):

    predictor = request.app.state.predictor

    return {
        "signs": [
            {
                "id": sign.replace(" ", "_"),
                "name": sign.title(),
                "gloss": sign
            }
            for sign in predictor.class_names
        ],
        "total": len(predictor.class_names)
    }


# =====================================================
# LIVE SIGN PREDICTION
# =====================================================

@app.post("/api/predict")
def predict_sign(
    payload: PredictionRequest,
    request: Request
):

    preprocessor = request.app.state.preprocessor
    predictor = request.app.state.predictor

    if len(payload.features) != len(
        payload.timestamps_ms
    ):

        raise HTTPException(
            status_code=422,
            detail="Frame and timestamp counts must match."
        )

    features = np.asarray(
        payload.features,
        dtype=np.float32
    )

    timestamps = np.asarray(
        payload.timestamps_ms,
        dtype=np.float64
    )

    if not np.isfinite(features).all():

        raise HTTPException(
            status_code=422,
            detail="Invalid landmark values."
        )

    if np.any(np.diff(timestamps) <= 0):

        raise HTTPException(
            status_code=422,
            detail="Timestamps must be strictly increasing."
        )

    if timestamps[-1] - timestamps[0] > 15000:

        raise HTTPException(
            status_code=422,
            detail="Recording cannot exceed 15 seconds."
        )

    if not np.isin(
        features[:, 150:158],
        [0, 1]
    ).all():

        raise HTTPException(
            status_code=422,
            detail="Invalid landmark masks."
        )

    # Check whether hands are present
    hand_present = (
        features[:, 150:152] == 1
    ).any(axis=1)

    if not hand_present.any():

        return {
            "status": "insufficient_landmarks",
            "predicted_sign": None,
            "target_sign": payload.target_sign,
            "target_match": None,
            "distance": None,
            "message": (
                "No hands were detected. Please keep "
                "your signing hand visible and try again."
            ),
            "experimental": True,
            "preprocessing": None
        }

    # Check whether a usable shoulder reference exists
    shoulders = features[:, 126:132].reshape(
        -1, 2, 3
    )[:, :, :2].copy()

    shoulders[:, :, 0] *= (
        payload.width / payload.height
    )

    shoulder_widths = np.linalg.norm(
        shoulders[:, 0] - shoulders[:, 1],
        axis=1
    )

    shoulder_present = (
        (features[:, 152] == 1)
        & (features[:, 153] == 1)
        & (shoulder_widths > 0.01)
    )

    if not shoulder_present.any():

        return {
            "status": "insufficient_landmarks",
            "predicted_sign": None,
            "target_sign": payload.target_sign,
            "target_match": None,
            "distance": None,
            "message": (
                "Please position yourself so both "
                "shoulders are visible."
            ),
            "experimental": True,
            "preprocessing": None
        }

    # Process raw webcam landmarks
    try:

        sequence, metadata = (
            preprocessor.preprocess(
                features,
                timestamps,
                payload.width,
                payload.height
            )
        )

    except ValueError as error:

        return {
            "status": "insufficient_landmarks",
            "predicted_sign": None,
            "target_sign": payload.target_sign,
            "target_match": None,
            "distance": None,
            "message": str(error),
            "experimental": True,
            "preprocessing": None
        }

    # Run the trained model
    try:

        result = predictor.evaluate_practice(
            sequence,
            payload.target_sign
        )

    except Exception:

        logger.exception("CueIn prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )

    result["model"] = (
        "Wrist-DTW Hybrid"
        if request.app.state.model_choice == "hybrid"
        else "KNN"
    )
    result["preprocessing"] = metadata

    return result
