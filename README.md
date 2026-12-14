# AI Model — Dataset Preparation First

This repository currently prioritizes video dataset preparation. It extracts frames and creates a manifest for manual person-level annotation. It does not run face recognition during this stage.

## Confirmed identity labels
- Tantoluwa — identified by the project owner as the man in black in the first supplied clip.
- Lordina — identified by the project owner as the woman in the patterned top.
- Patricia — identified by the project owner as the other woman in the white top.
- UNKNOWN — use when the identity cannot be confidently confirmed.

## Setup (Windows / VS Code)
Use Python 3.10 or 3.11:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Add videos and extract frames
Copy source clips into dataset/raw_videos/ (this folder is local and ignored by Git), then run:

    python prepare_dataset.py extract

Default sampling is one frame per second. To sample twice per second:

    python prepare_dataset.py extract --every-seconds 0.5

To use a different video path:

    python prepare_dataset.py extract --source "C:\Videos\clip.mov"

The script saves images in dataset/extracted_frames/<video-name>/ and writes frame_manifest.csv with each image path, source video, frame index and timestamp. Identity and bounding-box fields remain blank for manual annotation.

## Annotation
See DATASET_GUIDE.md and dataset/annotations/annotations_template.csv. Use one row per person per frame. Ask the project owner whenever a person's label is unclear. Do not infer identity from clothing alone.

## Split and validate
After at least three distinct source videos are available:

    python prepare_dataset.py split
    python prepare_dataset.py validate

The split keeps all frames from a source video in one partition to reduce near-duplicate leakage.

## First supplied clip processed

The first supplied clip (IMG_0882.MOV) has been extracted locally at one frame per second: 13 frames from 0s through 12s. A separate local dataset archive contains those frames, a frame manifest, and 35 person-level annotation rows for Tantoluwa, Lordina and Patricia. The boxes are approximate first-pass annotations and must be reviewed before training. This personal dataset is not committed to this repository.

To render annotation overlays and check labels/box bounds after placing the dataset under dataset/:

    python review_annotations.py

The review tool expects dataset/annotations/annotations.csv and image paths relative to dataset/. It writes visual overlays to dataset/annotated_preview/.

Only one source video is currently available, so no train/validation/test split has been assigned. Add more independent videos before splitting by source video.

## Recognition stage (not part of current work)
Recognition code is retained in main.py for later development. Its dependencies are separated in requirements-recognition.txt and should not be installed during dataset preparation. Recognition, embeddings, tracking, threshold calibration and evaluation have not been validated.

## Privacy
Never commit raw videos, extracted frames, named annotation exports, face crops, embeddings or model weights to GitHub, even in a private repository. Keep personal data local or in approved access-controlled storage. The repository contains source code and blank templates only.
