# AI Model — Face Dataset and Recognition

This is a consent-based class facial-recognition project. The current stage is dataset preparation and human-confirmed identity labeling; model training and recognition evaluation are not yet complete.

## Confirmed identities
- Dr. Yaw Yeboah
- Lordina
- Patricia
- Prince
- David
- Sir. Nathan
- Ezekiel
- Tantoluwa
- UNKNOWN — use when identity is not confidently established.

## Current dataset status
The local review package currently contains 76 face crops:
- Dr. Yaw Yeboah: 16
- Lordina: 32
- Tantoluwa: 22
- Patricia: 2
- Prince: 2
- Unidentified / pending review: 2

The 30 newly reviewed crops from IMG_0882 were confirmed by the project owner: the woman in the patterned top is Lordina and the man in black is Tantoluwa. These are multiple samples from one short clip, not 30 independent recording sessions.

The local archive is named `Ai-model-face-dataset-confirmed-76.zip`. It contains the organized identity folders, crop images, review manifest, contact sheets and status notes. Raw source videos are not included.

## Setup (Windows / VS Code)
Use Python 3.10 or 3.11:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Dataset workflow
See `DATASET_GUIDE.md` and `dataset/annotations/annotations_template.csv`. Keep one annotation per detected face, with a bounding box and a human-confirmed identity. Unknown faces must remain UNKNOWN or pending; do not guess.

The dataset must be split by source video, not by adjacent frames, to reduce near-duplicate leakage. At least three independent videos are required before a meaningful train/validation/test split.

## Recognition stage
Recognition code in `main.py` is an unvalidated MVP. Embeddings, threshold calibration, tracking, temporal smoothing, false-match analysis and held-out evaluation still need to be implemented and tested. Do not describe the model as accurate until those tests are complete.

## Data handling
The repository is private. Face crops and identity annotations are biometric personal data; restrict repository access to people who need it for the class assignment, do not publish it, and remove a person's data and derived samples if consent is withdrawn. Do not commit credentials, access tokens or unrelated personal information.
