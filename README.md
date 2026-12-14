# AI Model — Multi-Face Recognition MVP

A local, consent-based Python application for detecting multiple faces, matching them against enrolled people, drawing bounding boxes, and displaying enrolled folder names or UNKNOWN.

## Enrollment data layout

Create one folder per person who has explicitly consented to enrollment. The folder name becomes the display label.

    dataset/known_faces/
      Person_A/
        front.jpg
        side.jpg
      Person_B/
        front.jpg

Use multiple clear photos per person. Prefer one face per enrollment image.

## Windows 11 setup

Use Python 3.10 or 3.11 for the initial environment:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

If PowerShell blocks activation:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1

## Build the local face database

    python main.py enroll

This creates dataset/embeddings/embeddings.json locally. It is excluded from Git.

## Process a recorded video

    python main.py run --source "C:\path\to\video.mp4"

Default annotated output: outputs/annotated.mp4.

## Use the webcam

    python main.py run --source webcam

Press Q or Esc in the preview window to stop.

## Useful options

- --threshold 0.68: initial cosine-distance cutoff. This is not calibrated and is not a probability.
- --frame-skip 2: analyse every second frame to reduce processing load; boxes are reused between analysed frames.
- --output outputs/test.mp4: choose an output path.
- --output "": disable saving.
- --no-display: process without a preview window.

## Implementation notes

The MVP uses DeepFace with ArcFace embeddings and OpenCV detection. It is CPU-first. GPU acceleration depends on compatible TensorFlow/CUDA versions and drivers; GPU operation has not been verified. Face analysis on every frame can be slow. Tracking and temporal smoothing are not implemented yet.

The default threshold is only a starting point. Calibrate it using separate, consented validation footage and measure false accepts and false rejects. Similarity distance is not a confidence probability, and a match is not proof of identity.

## Privacy and data handling

- Enroll only people who knowingly consent to this specific use.
- Do not use this system to identify strangers or conduct covert monitoring.
- Never commit raw videos, face crops, identity labels, embeddings, or model weights to GitHub. A private repository is not a biometric-data vault.
- Keep sensitive data local with restricted access. Delete source enrollment images and derived embeddings if consent is withdrawn.
- Keep enrollment samples separate from evaluation footage. Do not test on the same images used to enroll people.
- Do not use recognition as the sole basis for consequential decisions.

## Current status

The first code version is committed, but it has not yet been executed on the target computer or tested with the actual dataset. Next: confirm the home computer's Python version and operating system, run installation, then inspect the supplied videos and their annotation format. We will then add annotation parsing, tracking, threshold calibration, and evaluation.
