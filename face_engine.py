"""Shared face-recognition utilities for the AI Model project.

ArcFace is a pretrained feature extractor. This project enrolls labelled faces
by storing embeddings; it does not train ArcFace weights from scratch.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from deepface import DeepFace

ROOT = Path(__file__).resolve().parent
KNOWN_DIR = ROOT / "dataset" / "known_faces"
DATABASE_PATH = ROOT / "dataset" / "embeddings" / "arcface_embeddings.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAME = "ArcFace"
NORMALIZATION = "ArcFace"
SCHEMA_VERSION = 1
LOGGER = logging.getLogger("ai_model")


def represent_faces(
    image: np.ndarray,
    detector_backend: str = "opencv",
    model_name: str = MODEL_NAME,
) -> list[dict[str, Any]]:
    """Return ArcFace embeddings and face boxes for all faces in an image."""
    results = DeepFace.represent(
        img_path=image,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
        align=True,
        normalization=NORMALIZATION,
    )
    return results if isinstance(results, list) else [results]


def detect_faces(
    image: np.ndarray, detector_backend: str = "opencv"
) -> list[dict[str, Any]]:
    """Detect faces without calculating identity embeddings."""
    results = DeepFace.extract_faces(
        img_path=image,
        detector_backend=detector_backend,
        enforce_detection=True,
        align=True,
        color_face="bgr",
    )
    faces = results if isinstance(results, list) else [results]
    return [{"facial_area": item.get("facial_area", {})} for item in faces]


def largest_face(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the largest face in a labelled crop."""
    return max(
        items,
        key=lambda item: (
            item.get("facial_area", {}).get("w", 0)
            * item.get("facial_area", {}).get("h", 0)
        ),
    )


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm == 0.0 or second_norm == 0.0:
        return 1.0
    return float(1.0 - np.dot(first, second) / (first_norm * second_norm))


def load_database(path: Path = DATABASE_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Embedding database not found: {path}. Run 'python train.py' first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported embedding database schema. Re-run python train.py.")
    if data.get("model_name") != MODEL_NAME:
        raise ValueError("Database model does not match the configured ArcFace model.")
    identities = data.get("identities")
    if not isinstance(identities, dict) or not identities:
        raise ValueError("Embedding database contains no enrolled identities.")
    return data


def identify(
    embedding: np.ndarray,
    database: dict[str, Any],
    threshold: float,
) -> tuple[str, float]:
    """Nearest-neighbour cosine matching with an UNKNOWN rejection option."""
    best_identity = "UNKNOWN"
    best_distance = float("inf")
    for identity, vectors in database["identities"].items():
        for values in vectors:
            known = np.asarray(values, dtype=np.float32)
            if known.shape != embedding.shape:
                continue
            distance = cosine_distance(embedding, known)
            if distance < best_distance:
                best_identity, best_distance = identity, distance
    if best_distance > threshold:
        return "UNKNOWN", best_distance
    return best_identity, best_distance
