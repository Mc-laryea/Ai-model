#!/usr/bin/env python3
"""Create the local ArcFace enrollment database from labelled face folders.

Expected layout:
  dataset/known_faces/Identity_Name/person_001.jpg
  dataset/known_faces/Another_Name/person_001.jpg

This is enrollment/feature extraction using pretrained ArcFace, not training a
new neural network. The generated biometric database stays local and is ignored
by Git.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_engine import (
    DATABASE_PATH,
    IMAGE_EXTENSIONS,
    KNOWN_DIR,
    MODEL_NAME,
    NORMALIZATION,
    SCHEMA_VERSION,
    largest_face,
    represent_faces,
)

LOG = logging.getLogger("ai_model")


def build_database(
    known_dir: Path,
    database_path: Path,
    detector_backend: str,
    min_images: int,
    recursive: bool,
) -> dict[str, Any]:
    if not known_dir.is_dir():
        raise FileNotFoundError(
            f"Known-face directory does not exist: {known_dir}\n"
            "Create dataset/known_faces/<Identity_Name>/ and add confirmed face images."
        )

    identity_dirs = sorted(path for path in known_dir.iterdir() if path.is_dir())
    if not identity_dirs:
        raise RuntimeError(f"No identity folders found inside {known_dir}")

    identities: dict[str, list[list[float]]] = {}
    report: dict[str, dict[str, int]] = {}
    embedding_dimension: int | None = None

    for identity_dir in identity_dirs:
        pattern = "**/*" if recursive else "*"
        image_paths = sorted(
            path for path in identity_dir.glob(pattern)
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        vectors: list[list[float]] = []
        skipped = 0

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                LOG.warning("Unreadable image skipped: %s", image_path)
                skipped += 1
                continue

            try:
                faces = represent_faces(image, detector_backend, MODEL_NAME)
            except ValueError as exc:
                # DeepFace commonly raises ValueError when no face is found.
                LOG.warning("No usable face in %s (%s)", image_path.name, exc)
                skipped += 1
                continue

            if not faces:
                LOG.warning("No face returned for %s", image_path)
                skipped += 1
                continue

            selected = largest_face(faces)
            vector = np.asarray(selected["embedding"], dtype=np.float32)
            if vector.ndim != 1 or not np.all(np.isfinite(vector)):
                LOG.warning("Invalid embedding skipped: %s", image_path)
                skipped += 1
                continue

            if embedding_dimension is None:
                embedding_dimension = int(vector.size)
            elif vector.size != embedding_dimension:
                raise ValueError(
                    f"Inconsistent embedding size in {image_path}: "
                    f"{vector.size} instead of {embedding_dimension}"
                )

            vectors.append(vector.astype(float).tolist())

        report[identity_dir.name] = {"found": len(image_paths), "enrolled": len(vectors), "skipped": skipped}
        if len(vectors) < min_images:
            LOG.warning(
                "%s has %d usable image(s); minimum is %d. Identity excluded.",
                identity_dir.name, len(vectors), min_images
            )
            continue

        identities[identity_dir.name] = vectors
        LOG.info("%s: enrolled %d/%d image(s)", identity_dir.name, len(vectors), len(image_paths))

    if not identities:
        raise RuntimeError(
            "No identities met the minimum-image requirement. Check image folders and face crops."
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "normalization": NORMALIZATION,
        "detector_backend_used_for_enrollment": detector_backend,
        "embedding_dimension": embedding_dimension,
        "identity_count": len(identities),
        "image_count": sum(len(vectors) for vectors in identities.values()),
        "identities": identities,
    }

    database_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = database_path.with_suffix(database_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary_path, database_path)

    LOG.info("Enrollment complete: %d identities, %d face embeddings.",
             payload["identity_count"], payload["image_count"])
    LOG.info("Local database saved to: %s", database_path)
    for identity, counts in report.items():
        LOG.info("Summary | %-20s found=%d enrolled=%d skipped=%d",
                 identity, counts["found"], counts["enrolled"], counts["skipped"])
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enroll labelled faces with pretrained ArcFace.")
    parser.add_argument("--known-dir", type=Path, default=KNOWN_DIR)
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--detector", default="opencv",
                        help="DeepFace detector backend, e.g. opencv, retinaface, mtcnn")
    parser.add_argument("--min-images", type=int, default=1,
                        help="Minimum usable images required per identity (default: 1)")
    parser.add_argument("--recursive", action="store_true",
                        help="Also search inside nested folders under each identity")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if args.min_images < 1:
        LOG.error("--min-images must be at least 1")
        return 2
    try:
        build_database(args.known_dir, args.database, args.detector, args.min_images, args.recursive)
        return 0
    except Exception:
        LOG.exception("Enrollment failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
