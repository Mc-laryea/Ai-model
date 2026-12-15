#!/usr/bin/env python3
"""Run live webcam or recorded-video face detection and recognition."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_engine import detect_faces, identify, load_database, represent_faces

LOG = logging.getLogger("ai_model")


def parse_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def get_faces(frame: np.ndarray, mode: str, detector: str) -> list[dict[str, Any]]:
    try:
        if mode == "detect":
            return detect_faces(frame, detector)
        return represent_faces(frame, detector)
    except ValueError:
        # No face in this frame is normal; other errors should remain visible.
        return []


def annotate(
    frame: np.ndarray,
    faces: list[dict[str, Any]],
    mode: str,
    database: dict[str, Any] | None,
    threshold: float,
) -> np.ndarray:
    height, width = frame.shape[:2]
    for face in faces:
        area = face.get("facial_area") or {}
        try:
            x, y, box_w, box_h = (int(area[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            continue

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width - 1, x + box_w), min(height - 1, y + box_h)
        if x2 <= x1 or y2 <= y1:
            continue

        if mode == "recognize" and database is not None:
            vector = np.asarray(face.get("embedding", []), dtype=np.float32)
            if vector.size == 0:
                label = "UNKNOWN"
            else:
                name, distance = identify(vector, database, threshold)
                label = name if name == "UNKNOWN" else f"{name} ({distance:.2f})"
        else:
            label = "FACE"

        color = (0, 180, 70) if label not in {"UNKNOWN", "FACE"} else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.55, 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        label_top = max(0, y1 - text_h - baseline - 8)
        cv2.rectangle(frame, (x1, label_top), (min(width - 1, x1 + text_w + 10), y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, max(text_h + 2, y1 - 7)),
                    font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def run(
    source: str,
    mode: str,
    detector: str,
    threshold: float,
    output: str | None,
    display: bool,
    frame_skip: int,
) -> None:
    database = load_database() if mode == "recognize" else None
    source_value = 0 if source.lower() in {"webcam", "camera"} else parse_source(source)
    capture = cv2.VideoCapture(source_value)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    frame_index = 0
    cached_faces: list[dict[str, Any]] = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < 1 or fps > 120:
            fps = 25.0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_skip == 0:
                cached_faces = get_faces(frame, mode, detector)

            annotated = annotate(frame.copy(), cached_faces, mode, database, threshold)

            if output and writer is None:
                output_path = Path(output)
                if not output_path.is_absolute():
                    output_path = Path(__file__).resolve().parent / output_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                frame_h, frame_w = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps), (frame_w, frame_h)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")
                LOG.info("Saving annotated video to %s", output_path)

            if writer is not None:
                writer.write(annotated)

            if display:
                cv2.imshow("AI Model | Face Recognition (Q or ESC to quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_index += 1

        if frame_index == 0:
            raise RuntimeError("The video source opened, but no frames were received.")
        LOG.info("Finished. Processed %d frame(s).", frame_index)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live face detection and recognition.")
    parser.add_argument("--source", default="webcam",
                        help="'webcam', camera index such as 0, or a video file path")
    parser.add_argument("--mode", choices=("detect", "recognize"), default="recognize")
    parser.add_argument("--detector", default="opencv",
                        help="DeepFace detector backend, e.g. opencv or retinaface")
    parser.add_argument("--threshold", type=float, default=0.68,
                        help="Cosine-distance cutoff; provisional and not accuracy-calibrated")
    parser.add_argument("--output", default=None,
                        help="Optional output video, e.g. outputs/annotated.mp4")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open a preview window (useful with --output)")
    parser.add_argument("--frame-skip", type=int, default=1,
                        help="Run face analysis once every N frames; boxes are reused between analyses")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if not 0 < args.threshold < 2:
        LOG.error("--threshold must be between 0 and 2")
        return 2
    if args.frame_skip < 1:
        LOG.error("--frame-skip must be at least 1")
        return 2
    if args.no_display and not args.output:
        LOG.error("--no-display requires --output, otherwise there is nowhere to show results")
        return 2
    try:
        run(args.source, args.mode, args.detector, args.threshold,
            args.output, not args.no_display, args.frame_skip)
        return 0
    except Exception:
        LOG.exception("Inference failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
