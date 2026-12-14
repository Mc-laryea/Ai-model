#!/usr/bin/env python3
"""Validate and render person-box annotations for the class dataset.

This tool does not detect faces, identify people, or train a recognition model.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import cv2

LABELS = {"Tantoluwa", "Lordina", "Patricia", "UNKNOWN"}
REQUIRED = {"image_path", "identity", "bbox_x", "bbox_y", "bbox_width", "bbox_height"}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("dataset/annotations/annotations.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("dataset/annotated_preview"))
    args = parser.parse_args()
    if not args.annotations.is_file():
        parser.error(f"Annotation CSV not found: {args.annotations}")
    args.output.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.annotations.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            parser.error("Missing CSV columns: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, 2):
            image_path = args.dataset_root / row["image_path"]
            if not image_path.is_file():
                print(f"Row {line}: image not found: {image_path}")
                errors += 1
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Row {line}: OpenCV could not read image: {image_path}")
                errors += 1
                continue
            label = row["identity"].strip()
            if label not in LABELS:
                print(f"Row {line}: unsupported identity label: {label!r}")
                errors += 1
                continue
            try:
                x, y, w, h = [int(float(row[k])) for k in
                              ("bbox_x", "bbox_y", "bbox_width", "bbox_height")]
            except (TypeError, ValueError):
                print(f"Row {line}: invalid bounding-box numbers")
                errors += 1
                continue
            height, width = image.shape[:2]
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
                print(f"Row {line}: box outside image bounds ({width}x{height}): {(x,y,w,h)}")
                errors += 1
                continue
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(image, label, (x, max(28, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            name = Path(row["image_path"]).stem + "_annotated.jpg"
            cv2.imwrite(str(args.output / name), image)
    print(f"Annotation review images written to: {args.output}")
    print("Validation passed." if errors == 0 else f"Validation found {errors} issue(s).")
    return 0 if errors == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
