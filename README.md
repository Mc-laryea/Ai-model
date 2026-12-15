# AI Model — Face Detection & Recognition

A local, consent-based class project for detecting faces and recognizing enrolled classmates. The system uses **OpenCV + DeepFace + ArcFace**. It does not train a neural network from scratch: ArcFace generates a numerical embedding for each enrolled face, and live embeddings are compared with those stored locally.

## Confirmed identity roster
- Dr. Yaw Yeboah
- Lordina
- Patricia
- Prince
- David
- Sir. Nathan
- Ezekiel
- Tantoluwa

The recognition system must return `UNKNOWN` when no enrolled identity is a sufficiently close match. Names are folder names under `dataset/known_faces/`.

## 1. Install (Windows / VS Code)
Use Python 3.10 or 3.11. In the repository terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

First run downloads the required DeepFace model weights automatically. Keep an internet connection available for that initial download.

## 2. Import the confirmed dataset

The 88 confirmed face crops are packaged separately as `Ai-model-enrollment-ready.zip`. Extract it into the repository root so the images land in `dataset/known_faces/<Identity>/` and the reviewed manifest lands in `dataset/annotations/`.

You can use the helper script:

```powershell
.\scripts\import_confirmed_dataset.ps1 -ArchivePath "C:\\path\\to\\Ai-model-enrollment-ready.zip"
```

The identity folders are Dr_Yaw_Yeboah, Lordina, Patricia, Prince, David, Sir_Nathan, Ezekiel and Tantoluwa. Use only the confirmed crops. Do not add rejected candidates or raw class videos. Several samples are adjacent frames from the same clips, so the dataset is suitable for an initial pipeline test but not a claim of robust real-world accuracy.

## 3. Extract facial features (enrollment)

```powershell
python main.py enroll
```

This detects faces in the labelled folders, extracts ArcFace embeddings, and writes a local database to `dataset/embeddings/arcface_embeddings.json`. The embedding database is generated locally and is ignored by Git.

## 4. Run live webcam inference

```powershell
python main.py run --source webcam --mode recognize
```

Press **Q** or **ESC** to stop. For face detection only (boxes without identity matching):

```powershell
python main.py run --source webcam --mode detect
```

For a video file:

```powershell
python main.py run --source "path\\to\\class_video.mp4" --mode recognize --output outputs/annotated.mp4
```

For a different camera index, use e.g. `--source 1`. Use `--frame-skip 2` to run detection every second frame if the webcam is slow.

## 5. Important model limitations
- The default cosine-distance threshold of 0.68 is a **starting value, not a validated accuracy claim**. It must be calibrated with separate test footage containing both enrolled classmates and unknown people.
- The current matcher uses nearest stored embedding. It is an MVP; tracking, temporal voting, per-person score analysis and formal false-accept/false-reject evaluation are future improvements.
- Several identities have very few confirmed images. Recognition performance for them will be weak until more varied, independently captured examples are added.
- On native Windows, TensorFlow commonly runs DeepFace inference on CPU. For NVIDIA GPU acceleration, use a compatible Linux/WSL2 CUDA + cuDNN setup; do not assume installing this requirements file enables GPU support on Windows.

## Data handling
This repository contains face images and identity labels, which are sensitive biometric data. Keep the repository private, limit access to classmates who need it for the assignment, do not publish it, and remove a person's images and derived embeddings if consent is withdrawn. Raw videos, generated embeddings, credentials and inference outputs are excluded from version control.
