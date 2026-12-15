# AI Model — Face Detection & Recognition

A local, consent-based class project for detecting faces and identifying enrolled classmates. The project uses **OpenCV + DeepFace + pretrained ArcFace**.

> Important terminology: ArcFace is a pretrained recognition model. The project does not train a new neural network from scratch. Its training/enrollment stage detects the confirmed face crops, extracts ArcFace feature vectors (embeddings), and stores them in a local database. Live inference extracts a new vector and compares it with the enrolled vectors.

## Confirmed identity roster

- Dr. Yaw Yeboah
- Lordina
- Patricia
- Prince
- David
- Sir. Nathan
- Ezekiel
- Tantoluwa

Names are taken from the folder names under `dataset/known_faces/`. A person who is not confidently matched must be labelled `UNKNOWN`.

## 1. Install on Windows

Use Python 3.10 or 3.11. Open the repository folder in VS Code, then open **Terminal → New Terminal**.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If the `py -3.11` command is unavailable, install Python 3.11 and enable the Python Launcher, or use the installed version with `python -m venv .venv`.

The first model run may download DeepFace/ArcFace weights. Keep an internet connection available until the download finishes.

## 2. Add the dataset when ready

Place only confirmed, consented face crops in this structure:

```text
dataset/
  known_faces/
    Dr_Yaw_Yeboah/
      face_001.jpg
      face_002.jpg
    Lordina/
      face_001.jpg
    Patricia/
    Prince/
    David/
    Sir_Nathan/
    Ezekiel/
    Tantoluwa/
```

Each image should contain one clearly visible face. The folder name becomes the recognised identity label. The current confirmed dataset archive is distributed separately; extract it into the repository root and check that the folders above exist before enrollment. Do not add raw class videos, rejected candidates, or unconfirmed images.

## 3. Enrollment / feature extraction

After adding the dataset, run:

```powershell
python train.py
```

This is the project's enrollment or feature-extraction stage. It:
1. Reads each identity folder.
2. Detects the face in each image.
3. Selects the largest face in the labelled crop.
4. Extracts the pretrained ArcFace embedding.
5. Saves the local database to `dataset/embeddings/arcface_embeddings.json`.

Optional arguments:

```powershell
python train.py --detector retinaface
python train.py --min-images 2
python train.py --recursive
```

Use `--recursive` only if identity folders contain nested folders. The default detector is OpenCV for a lighter initial setup. RetinaFace may improve detection in some conditions but is slower and may require additional downloads.

The embeddings file is intentionally excluded from Git. Re-run `python train.py` whenever the enrolled face images change.

## 4. Live webcam inference

Recognition (requires the enrollment database):

```powershell
python inference.py --source webcam --mode recognize
```

Detection only (draws boxes without names; does not require enrollment):

```powershell
python inference.py --source webcam --mode detect
```

Press **Q** or **ESC** in the preview window to stop.

For a recorded video:

```powershell
python inference.py --source "path\\to\\class_video.mp4" --mode recognize --output outputs/annotated.mp4
```

Use a different camera index with `--source 1`. If the camera is slow, analyse every second frame:

```powershell
python inference.py --source webcam --mode recognize --frame-skip 2
```

To save a video without opening a preview window:

```powershell
python inference.py --source "path\\to\\class_video.mp4" --mode recognize --output outputs/annotated.mp4 --no-display
```

The live system draws a bounding box around each detected face. Known identities are labelled with their name; unmatched faces are labelled `UNKNOWN`.

## 5. Recognition threshold and evaluation

The default cosine-distance threshold is `0.68`. This is a **provisional starting value**, not a measured accuracy result. A smaller distance means a closer embedding match. The threshold must be calibrated using separate test footage containing enrolled people and people who are not enrolled.

```powershell
python inference.py --source webcam --mode recognize --threshold 0.60
```

Do not choose a threshold just because it recognises one person correctly. Evaluate false matches and missed matches across different lighting, camera angles, distances, and expressions. Some identities currently have very few confirmed images, so their recognition results may be unreliable.

## 6. Troubleshooting

- **No face detected:** use clear, front-facing face crops with adequate resolution; try `--detector retinaface` during enrollment.
- **Embedding database missing:** add the confirmed face folders, then run `python train.py`.
- **Webcam will not open:** close other apps using the camera; try `--source 1` if the default camera index is not correct.
- **Slow webcam:** try `--frame-skip 2` or `3`.
- **PowerShell activation blocked:** use the process-scoped execution-policy command in the installation section.
- **First run is slow:** DeepFace may be downloading pretrained model weights.

## 7. Limitations and data handling

- This is a prototype, not a production-grade biometric security system.
- Several identities have only a small number of samples, and some images may be adjacent frames from the same clip. This limits generalisation.
- The matcher currently uses nearest-neighbour cosine distance. Face tracking, temporal voting, systematic threshold calibration, and formal false-accept/false-reject evaluation are future improvements.
- On native Windows, TensorFlow may run on CPU. NVIDIA GPU acceleration requires a compatible TensorFlow, CUDA, and cuDNN environment; installing the base requirements does not guarantee GPU use.
- Face images and identity labels are sensitive biometric data. Keep this repository private, restrict access, do not publish the images, and remove a person's images and derived embeddings if consent is withdrawn.
