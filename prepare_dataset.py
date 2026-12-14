#!/usr/bin/env python3
"""Extract video frames and manage a manually labelled dataset. No recognition."""
from __future__ import annotations
import argparse, csv, random, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO_DIR = ROOT / "dataset" / "raw_videos"
DEFAULT_FRAME_DIR = ROOT / "dataset" / "extracted_frames"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
FIELDS = ["image_path","source_video","frame_index","timestamp_ms","split","identity",
          "bbox_x","bbox_y","bbox_width","bbox_height","notes"]

def videos_from(source: Path):
    if source.is_file():
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video format: {source.suffix}")
        return [source]
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    raise FileNotFoundError(f"Video source does not exist: {source}")

def extract(source: Path, output: Path, every: float, image_ext: str, max_frames):
    if every <= 0: raise ValueError("--every-seconds must be greater than zero")
    paths = videos_from(source)
    if not paths: raise RuntimeError(f"No supported videos found in {source}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "frame_manifest.csv"
    new_manifest = not manifest.exists()
    written = 0
    with manifest.open("a", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=FIELDS)
        if new_manifest: writer.writeheader()
        for video in paths:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                print(f"WARNING: cannot open {video}", file=sys.stderr); continue
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = frame_count / fps if fps and fps > 0 else 0
            target_ms, frame_no, count = 0.0, 0, 0
            out_dir = output / video.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            while True:
                ok, frame = cap.read()
                if not ok: break
                timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms + 1 >= target_ms:
                    name = f"frame_{frame_no:08d}_t{int(timestamp_ms):010d}.{image_ext}"
                    dest = out_dir / name
                    if not dest.exists():
                        if cv2.imwrite(str(dest), frame):
                            writer.writerow({"image_path":dest.relative_to(ROOT).as_posix(),
                                "source_video":video.name,"frame_index":frame_no,
                                "timestamp_ms":round(timestamp_ms,2),"split":"","identity":"",
                                "bbox_x":"","bbox_y":"","bbox_width":"","bbox_height":"","notes":""})
                            written += 1; count += 1
                        else: print(f"WARNING: failed writing {dest}", file=sys.stderr)
                    target_ms += every * 1000
                    if max_frames and count >= max_frames: break
                frame_no += 1
            cap.release()
            print(f"{video.name}: {count} frames extracted; duration about {duration:.2f}s")
    print(f"New frames: {written}. Manifest: {manifest}")

def split_by_video(manifest: Path, seed: int):
    with manifest.open(newline="", encoding="utf-8-sig") as f: rows = list(csv.DictReader(f))
    sources = sorted({r["source_video"] for r in rows if r.get("source_video")})
    if len(sources) < 3: raise RuntimeError("At least 3 distinct videos are required for train/validation/test split.")
    rng = random.Random(seed); rng.shuffle(sources)
    n_test, n_val = max(1,round(len(sources)*.15)), max(1,round(len(sources)*.15))
    if n_test+n_val >= len(sources): n_test,n_val=1,1
    test=set(sources[:n_test]); val=set(sources[n_test:n_test+n_val])
    for r in rows:
        s=r["source_video"]
        r["split"]="test" if s in test else "validation" if s in val else "train"
    with manifest.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f"Split {len(sources)} source videos. Entire videos stay in one split.")

def validate(manifest: Path):
    errors=0
    with manifest.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        missing=set(FIELDS)-set(reader.fieldnames or [])
        if missing: raise ValueError("Missing columns: "+", ".join(sorted(missing)))
        for line,r in enumerate(reader,2):
            if not (ROOT/r["image_path"]).is_file():
                print(f"Row {line}: missing image {r['image_path']}"); errors+=1
            coords=[(r.get(k) or "").strip() for k in ("bbox_x","bbox_y","bbox_width","bbox_height")]
            if any(coords) and not all(coords):
                print(f"Row {line}: incomplete bounding box"); errors+=1
            elif all(coords):
                try:
                    x,y,w,h=map(float,coords)
                    if x<0 or y<0 or w<=0 or h<=0: raise ValueError
                except ValueError:
                    print(f"Row {line}: invalid bounding box"); errors+=1
            label=(r.get("identity") or "").strip().upper()
            if label and label not in {"TANTOLUWA","LORDINA","PATRICIA","UNKNOWN"}:
                print(f"Row {line}: unapproved label {label}"); errors+=1
    print("Validation passed." if not errors else f"Validation found {errors} issue(s).")
    return errors

def main():
    p=argparse.ArgumentParser(description="Video frame extraction and dataset annotation utilities")
    sub=p.add_subparsers(dest="cmd",required=True)
    e=sub.add_parser("extract"); e.add_argument("--source",type=Path,default=DEFAULT_VIDEO_DIR)
    e.add_argument("--output",type=Path,default=DEFAULT_FRAME_DIR)
    e.add_argument("--every-seconds",type=float,default=1.0)
    e.add_argument("--image-ext",choices=("jpg","png"),default="jpg")
    e.add_argument("--max-frames-per-video",type=int,default=None)
    s=sub.add_parser("split"); s.add_argument("--manifest",type=Path,default=DEFAULT_FRAME_DIR/"frame_manifest.csv")
    s.add_argument("--seed",type=int,default=42)
    v=sub.add_parser("validate"); v.add_argument("--manifest",type=Path,default=DEFAULT_FRAME_DIR/"frame_manifest.csv")
    a=p.parse_args()
    try:
        if a.cmd=="extract": extract(a.source,a.output,a.every_seconds,a.image_ext,a.max_frames_per_video)
        elif a.cmd=="split": split_by_video(a.manifest,a.seed)
        elif a.cmd=="validate": return 1 if validate(a.manifest) else 0
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
