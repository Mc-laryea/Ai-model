# AI Model — Facial Recognition System

A Python project for consent-based face detection, identity matching, and visual annotation in recorded video and live webcam streams.

## Planned behavior
- Detect multiple faces in a frame.
- Compare detected faces against an explicitly enrolled identity dataset.
- Draw a bounding box and the enrolled person's name for a confident match.
- Label unmatched faces as `UNKNOWN`.
- Support recorded video and webcam input.
- Keep enrollment records, face images, embeddings, and raw footage private.

## Project status
**Stage 1 — Repository foundation.** The repository structure and project rules are being established. The recognition pipeline is not yet validated against a real dataset. Thresholds and model choices must be evaluated on separate validation footage before deployment.

## Repository layout
```text
AI-model/
├── config/default.yaml
├── dataset/
│   ├── annotations/
│   ├── extracted_frames/
│   ├── known_faces/
│   ├── embeddings/
│   └── raw_videos/
├── models/
├── outputs/
├── src/
│   ├── detection/
│   ├── recognition/
│   ├── tracking/
│   └── visualization/
├── tests/
├── .gitignore
├── main.py
└── requirements.txt
```

## Privacy and consent
1. Enroll only people who have given informed consent for this specific use.
2. Do not use this project to identify strangers or monitor people without their knowledge.
3. Keep raw videos, face crops, identity labels, and biometric embeddings out of Git. The ignore rules help prevent accidental commits, but inspect `git status` before pushing.
4. Store sensitive data locally in access-controlled storage. A private GitHub repository is not a biometric-data vault.
5. Support deletion of a person's enrollment data and derived embeddings when consent is withdrawn.
6. Treat recognition as a tentative match, not proof of identity. Do not use it for consequential decisions.

## Initial setup
Recommended starting environment: Python 3.10 or 3.11.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

DeepFace may download model weights the first time it is used. Runtime compatibility and model downloads will be checked during implementation; successful installation alone does not mean the pipeline is production-ready.

## Dataset plan
Keep original videos in `dataset/raw_videos/` locally. Do not upload them to this repository. The annotation schema will be finalized after reviewing the footage and agreeing on consent and identity rules. Enrollment samples and evaluation footage must be kept separate.

## Hardware information needed
- Operating system and version
- CPU model
- RAM
- GPU model and available VRAM, if any
- Python version

## Next milestones
1. Confirm the development machine and Python environment.
2. Inspect supplied videos and establish consent and annotation rules.
3. Build repeatable frame extraction and annotation tools.
4. Implement detection, embedding generation, matching, and tracking.
5. Evaluate false matches and missed matches on held-out footage.
6. Add webcam/video commands and export annotated results.
