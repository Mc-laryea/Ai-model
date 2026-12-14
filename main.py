"""Local consent-based multi-face recognition MVP.
Enrollment: dataset/known_faces/<person_name>/*.(jpg|jpeg|png)
Run: python main.py enroll
     python main.py run --source webcam
     python main.py run --source path/to/video.mp4
"""
import argparse, json, logging, sys
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace

ROOT=Path(__file__).resolve().parent
KNOWN=ROOT/"dataset"/"known_faces"
DB=ROOT/"dataset"/"embeddings"/"embeddings.json"
EXT={".jpg",".jpeg",".png",".bmp",".webp"}
log=logging.getLogger("ai_model")

def faces(image, detector, model):
    try:
        result=DeepFace.represent(img_path=image,model_name=model,detector_backend=detector,enforce_detection=True,align=True)
        return result if isinstance(result,list) else [result]
    except Exception as exc:
        log.debug("No face / detector error: %s",exc)
        return []

def enroll(detector,model):
    if not KNOWN.exists(): raise FileNotFoundError(f"Create {KNOWN}/<person_name>/ and add consented photos.")
    db={}
    for folder in sorted(p for p in KNOWN.iterdir() if p.is_dir()):
        vectors=[]
        for photo in folder.iterdir():
            if photo.suffix.lower() not in EXT: continue
            image=cv2.imread(str(photo))
            if image is None: log.warning("Unreadable image: %s",photo); continue
            found=faces(image,detector,model)
            if not found: log.warning("No face in %s",photo); continue
            f=max(found,key=lambda x:x.get("facial_area",{}).get("w",0)*x.get("facial_area",{}).get("h",0))
            vectors.append([float(v) for v in f["embedding"]])
        if vectors:
            db[folder.name]=vectors
            log.info("Enrolled %s from %d image(s)",folder.name,len(vectors))
    if not db: raise RuntimeError("No usable enrollment faces found.")
    DB.parent.mkdir(parents=True,exist_ok=True)
    DB.write_text(json.dumps(db),encoding="utf-8")
    log.info("Local database saved: %s",DB)

def load_db():
    if not DB.exists(): raise FileNotFoundError("Run python main.py enroll first.")
    raw=json.loads(DB.read_text(encoding="utf-8"))
    return {n:[np.asarray(v,dtype=np.float32) for v in vs] for n,vs in raw.items()}

def distance(a,b):
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return 1.0 if denom==0 else float(1-np.dot(a,b)/denom)

def match(vector,db,threshold):
    scores=[(distance(vector,v),name) for name,vs in db.items() for v in vs]
    if not scores: return "UNKNOWN",float("inf")
    d,name=min(scores)
    return (name,d) if d<=threshold else ("UNKNOWN",d)

def annotate(frame,found,db,threshold):
    for f in found:
        a=f.get("facial_area",{})
        x,y,w,h=(int(a.get(k,0)) for k in ("x","y","w","h"))
        if w<=0 or h<=0: continue
        name,d=match(np.asarray(f["embedding"],dtype=np.float32),db,threshold)
        label=name if name=="UNKNOWN" else f"{name} [{d:.2f}]"
        cv2.rectangle(frame,(x,y),(x+w,y+h),(50,220,80),2)
        cv2.rectangle(frame,(x,max(0,y-28)),(x+max(100,len(label)*11),y),(50,220,80),-1)
        cv2.putText(frame,label,(x+4,max(18,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2,cv2.LINE_AA)
    return frame

def run(source,detector,model,threshold,output,show,skip):
    db=load_db()
    cap=cv2.VideoCapture(0 if source.lower() in ("webcam","camera") else source)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open source: {source}")
    writer=None; idx=0; cached=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not 1<=fps<=120: fps=25
        width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if output:
            path=Path(output); path=path if path.is_absolute() else ROOT/path
            path.parent.mkdir(parents=True,exist_ok=True)
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
            if not writer.isOpened(): raise RuntimeError(f"Cannot create output: {path}")
            log.info("Saving annotated video to %s",path)
        while True:
            ok,frame=cap.read()
            if not ok: break
            if idx%skip==0: cached=faces(frame,detector,model)
            result=annotate(frame.copy(),cached,db,threshold)
            if writer: writer.write(result)
            if show:
                cv2.imshow("AI Model - press Q to stop",result)
                if cv2.waitKey(1)&0xFF in (ord("q"),27): break
            idx+=1
    finally:
        cap.release()
        if writer: writer.release()
        if show: cv2.destroyAllWindows()
    log.info("Finished. Frames processed: %d",idx)

def main():
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    p=argparse.ArgumentParser(description="Consent-based face recognition")
    sub=p.add_subparsers(dest="cmd",required=True)
    e=sub.add_parser("enroll"); e.add_argument("--detector",default="opencv"); e.add_argument("--model",default="ArcFace")
    r=sub.add_parser("run"); r.add_argument("--source",required=True,help="'webcam' or video path")
    r.add_argument("--detector",default="opencv"); r.add_argument("--model",default="ArcFace")
    r.add_argument("--threshold",type=float,default=.68,help="Uncalibrated cosine-distance cutoff")
    r.add_argument("--output",default="outputs/annotated.mp4"); r.add_argument("--no-display",action="store_true")
    r.add_argument("--frame-skip",type=int,default=1)
    a=p.parse_args()
    try:
        if a.cmd=="enroll": enroll(a.detector,a.model)
        else:
            if not 0<a.threshold<2: raise ValueError("Threshold must be between 0 and 2.")
            if a.frame_skip<1: raise ValueError("--frame-skip must be at least 1.")
            run(a.source,a.detector,a.model,a.threshold,a.output or None,not a.no_display,a.frame_skip)
    except Exception as exc:
        log.error("%s",exc); return 1
    return 0

if __name__=="__main__": sys.exit(main())
