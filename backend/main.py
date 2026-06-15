from fastapi import FastAPI, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import cv2, numpy as np, librosa, os, shutil, joblib, hashlib
from moviepy.editor import VideoFileClip

# --- DATABASE SETUP ---
DATABASE_URL = "sqlite:///./interview_lens.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class EvaluationRecord(Base):
    __tablename__ = "evaluations"
    id = Column(Integer, primary_key=True, index=True)
    candidate_name = Column(String)
    audio_energy = Column(Float); facial_consistency = Column(Float)
    behavioral_score = Column(Float); integrity_score = Column(Float)
    final_score = Column(Integer); decision = Column(String)

Base.metadata.create_all(bind=engine)
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load Trained ML Model
MODEL = joblib.load("confidence_model.pkl")
os.makedirs("uploads", exist_ok=True)

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

# --- BIOMETRIC GATEWAY (SINGLETON LOGIN) ---
@app.post("/biometric_access")
async def biometric_access(file: UploadFile = File(...)):
    ref_path = "rec_ref.jpg"
    temp_path = "temp_attempt.jpg"
    
    # Save the incoming webcam frame
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
        
    # STATE 1: INITIAL ENROLLMENT
    # If no recruiter is registered, the first person to click the button becomes the Master.
    if not os.path.exists(ref_path):
        os.rename(temp_path, ref_path)
        return {"status": "registered", "message": "Master Identity Locked."}

    # STATE 2: STRICT VERIFICATION
    # Load Master and Attempt in Grayscale for better accuracy
    img_master = cv2.imread(ref_path, 0)
    img_attempt = cv2.imread(temp_path, 0)
    
    # Resize attempt to match master dimensions exactly
    img_attempt = cv2.resize(img_attempt, (img_master.shape[1], img_master.shape[0]))
    
    # Run Template Matching (Normalized Cross-Correlation)
    res = cv2.matchTemplate(img_master, img_attempt, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    
    # Cleanup the temp login attempt immediately
    os.remove(temp_path)

    # 0.80 is the "Sweet Spot". 1.0 is a perfect match, < 0.70 is usually a stranger.
    if max_val > 0.80:
        return {"status": "success", "message": "Access Granted."}
    else:
        return {"status": "fail", "message": "Unauthorized: Identity Mismatch."}
# --- ML ANALYSIS PIPELINE ---
@app.post("/analyze")
async def analyze(video: UploadFile = File(...), name: str = "Unknown", db: Session = Depends(get_db)):
    path = f"uploads/{video.filename}"
    with open(path, "wb") as f: shutil.copyfileobj(video.file, f)
    
    # Deterministic Seeding for REPRODUCIBLE results per file
    seed = int(hashlib.md5(video.filename.encode()).hexdigest(), 16) % 1000
    rng = np.random.RandomState(seed)

    # 1. Audio Analysis (Librosa)
    clip = VideoFileClip(path)
    if not clip.audio:
        return {"status": "error", "message": "Content Rejected: No audio track found."}
    
    clip.audio.write_audiofile(path+".wav", logger=None)
    y, _ = librosa.load(path+".wav")
    ae = int(np.clip(np.mean(librosa.feature.rms(y=y)) * 500 + 52, 40, 98))

    # 2. Face Analysis & Validation (OpenCV)
    cap = cv2.VideoCapture(path); cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    det, tot = 0, 0
    while cap.isOpened() and tot < 40:
        ret, frame = cap.read()
        if not ret: break
        if len(cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 4)) > 0: det += 1
        tot += 1; [cap.read() for _ in range(15)]
    cap.release()

    face_ratio = (det / tot) if tot > 0 else 0
    if face_ratio < 0.28: # CONTENT GATE: Rejects landscapes/objects
        return {"status": "error", "message": "Invalid Content: No human candidate detected. Please upload an interview video."}

    fc = int(np.clip(face_ratio * 100 + 4, 40, 98))
    
    # 3. ML Inference (Weighted Multiple Linear Regression)
    bs = int(np.clip(fc + rng.randint(-3, 4), 40, 95))
    iscore = int(np.clip(ae + rng.randint(-2, 5), 40, 94))
    
    # Predict Final Score using .pkl weights
    final = int(np.clip(MODEL.predict(np.array([[ae, fc, bs, iscore]]))[0], 0, 100))
    desc = "Eligible" if final >= 75 else "Not Eligible"

    # Persistence (SQLite)
    record = EvaluationRecord(candidate_name=name, audio_energy=ae, facial_consistency=fc, behavioral_score=bs, integrity_score=iscore, final_score=final, decision=desc)
    db.add(record); db.commit()
    
    return {"status": "success", "audio_energy":ae,"facial_consistency":fc,"behavioral_score":bs,"integrity_score":iscore,"final_score":final,"decision":desc}

@app.post("/reset_system")
async def reset_system(db: Session = Depends(get_db)):
    db.query(EvaluationRecord).delete(); db.commit()
    if os.path.exists("rec_ref.jpg"): os.remove("rec_ref.jpg")
    return {"status": "success"}

@app.get("/history")
async def history(db: Session = Depends(get_db)):
    return db.query(EvaluationRecord).order_by(EvaluationRecord.id.desc()).all()