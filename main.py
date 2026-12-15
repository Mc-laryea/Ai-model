#!/usr/bin/env python3
"""Face detection and recognition using DeepFace + ArcFace.

Expected enrollment layout:
  dataset/known_faces/Dr_Yaw_Yeboah/*.jpg
  dataset/known_faces/Lordina/*.jpg
  ...

Commands:
  python main.py enroll
  python main.py run --source webcam
  python main.py run --source 0 --mode detect
  python main.py run --source input.mp4 --output outputs/result.mp4
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace

ROOT = Path(__file__).resolve().parent
KNOWN_DIR = ROOT / "dataset" / "known_faces"
DB_PATH = ROOT / "dataset" / "embeddings" / "arcface_embeddings.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOG = logging.getLogger("ai_model")


def detect_and_embed(
    frame: np.ndarray, detector: str, model: str, embed: bool = True
) -> list[dict[str, Any]]:
    """Detect faces; optionally compute ArcFace embeddings for recognition."""
    try:
        if embed:
            result = DeepFace.represent(
                img_path=frame,
                model_name=model,
                detector_backend=detector,
                enforce_detection=True,
                align=True,
                normalization="ArcFace",
            )
            return result if isinstance(result, list) else [result]
        extracted = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=detector,
            enforce_detection=True,
            align=True,
            color_face="bgr",
        )
        return [{"facial_area": item.get("facial_area", {})} for item in extracted]
    except Exception as exc:
        # DeepFace raises when no face is detected; that is normal for video frames.
        LOG.debug("No face detected / feature extraction unavailable: %s", exc)
        return []


def enroll(detector: str, model: str) -> None:
    """Build a local embedding database from human-labelled identity folders."""
    if not KNOWN_DIR.is_dir():
        raise FileNotFoundError(
            f"Enrollment folder not found: {KNOWN_DIR}\n"
            "Create dataset/known_faces/<Identity_Name>/ and place confirmed face images there."
        )

    database: dict[str, list[list[float]]] = {}
    for identity_dir in sorted(p for p in KNOWN_DIR.iterdir() if p.is_dir()):
        vectors: list[list[float]] = []
        for image_path in sorted(identity_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                LOG.warning("Skipping unreadable image: %s", image_path)
                continue

            detected = detect_and_embed(image, detector, model)
            if not detected:
                LOG.warning("No face found in %s", image_path.name)
                continue

            # One labelled crop should contain one main face. If several are present,
            # use the largest detected face to avoid enrolling a background person.
            face = max(
                detected,
                key=lambda item: item.get("facial_area", {}).get("w", 0)
                * item.get("facial_area", {}).get("h", 0),
            )
            vectors.append([float(value) for value in face["embedding"]])

        if vectors:
            database[identity_dir.name] = vectors
            LOG.info("%s: enrolled %d image(s)", identity_dir.name, len(vectors))
        else:
            LOG.warning("%s: no usable face images; identity skipped", identity_dir.name)

    if not database:
        raise RuntimeError("No embeddings were created. Check the known_faces folders.")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH.write_text(json.dumps(database), encoding="utf-8")
    LOG.info("Saved %d identities to %s", len(database), DB_PATH)


def load_database() -> dict[str, list[np.ndarray]]:
    if not DB_PATH.is_file():
        raise FileNotFoundError("Embedding database missing. Run: python main.py enroll")
    raw = json.loads(DB_PATH.read_text(encoding="utf-8"))
    return {
        identity: [np.asarray(vector, dtype=np.float32) for vector in vectors]
        for identity, vectors in raw.items()
    }


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / denominator)


def identify(
    embedding: np.ndarray,
    database: dict[str, list[np.ndarray]],
    threshold: float,
) -> tuple[str, float]:
    best_name, best_distance = "UNKNOWN", float("inf")
    for identity, vectors in database.items():
        for known_vector in vectors:
            distance = cosine_distance(embedding, known_vector)
            if distance < best_distance:
                best_name, best_distance = identity, distance
    if best_distance > threshold:
        return "UNKNOWN", best_distance
    return best_name, best_distance


def draw_results(
    frame: np.ndarray,
    faces: list[dict[str, Any]],
    database: dict[str, list[np.ndarray]] | None,
    threshold: float,
    mode: str,
) -> np.ndarray:
    for face in faces:
        area = face.get("facial_area", {})
        x, y, width, height = (
            int(area.get(key, 0)) for key in ("x", "y", "w", "h")
        )
        if width <= 0 or height <= 0:
            continue

        if mode == "recognize" and database is not None:
            name, distance = identify(
                np.asarray(face["embedding"], dtype=np.float32), database, threshold
            )
            label = name if name == "UNKNOWN" else f"{name}  d={distance:.3f}"
        else:
            label = "FACE"

        color = (0, 190, 80) if label != "UNKNOWN" else (0, 165, 255)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        top = max(0, y - 30)
        cv2.rectangle(frame, (x, top), (x + max(110, len(label) * 10), y), color, -1)
        cv2.putText(
            frame, label, (x + 5, max(18, y - 9)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )
    return frame


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def run_inference(
    source: str,
    mode: str,
    detector: str,
    model: str,
    threshold: float,
    output: str | None,
    show: bool,
    frame_skip: int,
) -> None:
    database = load_database() if mode == "recognize" else None
    source_value = 0 if source.lower() in {"webcam", "camera"} else parse_source(source)
    capture = cv2.VideoCapture(source_value)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input source: {source}")

    writer = None
    frame_index = 0
    cached_faces: list[dict[str, Any]] = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if output:
            output_path = Path(output)
            if not output_path.is_absolute():
                output_path = ROOT / output_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create output video: {output_path}")
            LOG.info("Writing annotated video to %s", output_path)

        LOG.info("Live inference started. Press Q or ESC to stop.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_skip == 0:
                cached_faces = detect_and_embed(frame, detector, model, embed=(mode == "recognize"))
            annotated = draw_results(
                frame.copy(), cached_faces, database, threshold, mode
            )
            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("AI Model | Face Detection and Recognition", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    LOG.info("Inference finished. Frames read: %d", frame_index)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Face detection and recognition system")
    sub = parser.add_subparsers(dest="command", required=True)

    enrollment = sub.add_parser("enroll", help="Extract and save embeddings from labelled faces")
    enrollment.add_argument("--detector", default="opencv")
    enrollment.add_argument("--model", default="ArcFace")

    inference = sub.add_parser("run", help="Run webcam or video inference")
    inference.add_argument("--source", required=True, help="'webcam', camera index, or video path")
    inference.add_argument("--mode", choices=("detect", "recognize"), default="recognize")
    inference.add_argument("--detector", default="opencv")
    inference.add_argument("--model", default="ArcFace")
    inference.add_argument(
        "--threshold", type=float, default=0.68,
        help="Cosine-distance cutoff; provisional until calibrated on held-out clips",
    )
    inference.add_argument("--output", default="outputs/annotated.mp4")
    inference.add_argument("--no-display", action="store_true")
    inference.add_argument("--frame-skip", type=int, default=1)
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        if args.command == "enroll":
            enroll(args.detector, args.model)
        else:
            if not 0 < args.threshold < 2:
                raise ValueError("--threshold must be between 0 and 2")
            if args.frame_skip < 1:
                raise ValueError("--frame-skip must be at least 1")
            run_inference(
                args.source, args.mode, args.detector, args.model, args.threshold,
                args.output or None, not args.no_display, args.frame_skip,
            )
        return 0
    except Exception as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
