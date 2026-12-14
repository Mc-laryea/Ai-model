# Dataset preparation workflow

This stage prepares images and annotations only. It does not recognize faces, assign identities automatically, or create biometric embeddings.

## Approved labels
- Tantoluwa
- Lordina
- Patricia
- UNKNOWN (identity unclear or not approved)

Never guess a person's name. Ask the dataset owner when a label is uncertain.

## Folder layout
dataset/
  raw_videos/          source videos (local only)
  extracted_frames/    extracted images and frame manifest (local only)
  annotations/         annotation template
  known_faces/         reserved for later, local-only enrollment data
  embeddings/           reserved for later, local-only biometric vectors

## Windows / VS Code setup
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Copy videos into dataset/raw_videos/ and extract one frame per second:
    python prepare_dataset.py extract

For a single video or a different sampling interval:
    python prepare_dataset.py extract --source "C:\Videos\class_video.mov" --every-seconds 0.5

Frames are saved under dataset/extracted_frames/<video-name>/. The frame_manifest.csv records image path, source video, frame index and timestamp. Identity and bounding-box fields remain blank until manually annotated.

## Annotation format
Use one CSV row per person per frame. If three people appear in a frame, create three rows with the same image_path and separate identity/bounding-box values. Bounding boxes are pixel coordinates from the top-left: bbox_x, bbox_y, bbox_width, bbox_height.

Fill identity only after confirmation. The approved labels are Tantoluwa, Lordina, Patricia and UNKNOWN. Leave identity blank while waiting for clarification. The annotations_template.csv file contains the required header.

## Train / validation / test split
After at least three source videos have been extracted:
    python prepare_dataset.py split

The split is by whole source video, not by individual frames, to reduce near-duplicate frame leakage across training and test sets. Small datasets may not support reliable evaluation; report that limitation honestly.

## Validate
    python prepare_dataset.py validate

## First video label guidance
The dataset owner's mapping for the first supplied clip is: man in black = Tantoluwa; woman in patterned top = Lordina; other woman in white top = Patricia. Confirm the visible person in each sampled frame before adding an annotation. Clothing is not a reliable identity feature on its own.

## Privacy
Do not commit raw videos, extracted frames, named annotations, face crops, embeddings or model weights to GitHub. Keep these files local or in approved access-controlled storage. The repository contains code and templates only.

Recognition, embeddings, threshold calibration, tracking and model evaluation are future stages.
