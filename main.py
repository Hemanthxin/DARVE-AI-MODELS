from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uuid, os, shutil

from darve_yolo import get_object_score
from darve_vit import get_ritual_score
from darve_siamese import get_scene_score
from darve_core import DarveSignals, darve_decide

app = FastAPI(
    title="DARVE AI Verification API",
    description="End-to-end Pooja Verification using YOLO + ViT + Siamese CNN",
    version="1.0"
)

# CORS (safe for public AI service)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Local writable directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def root():
    return {"status": "DARVE AI running"}

@app.post("/verify")
async def verify_pooja(
    today_image: UploadFile = File(...),
    yesterday_image: UploadFile = File(...)
):
    today_path = f"{UPLOAD_DIR}/{uuid.uuid4()}_today.jpg"
    yest_path = f"{UPLOAD_DIR}/{uuid.uuid4()}_yesterday.jpg"

    with open(today_path, "wb") as f:
        shutil.copyfileobj(today_image.file, f)

    with open(yest_path, "wb") as f:
        shutil.copyfileobj(yesterday_image.file, f)

    # ---- AI PIPELINE ----
    object_score, active_pooja_score, active_reasons = get_object_score(today_path)
    ritual_score = get_ritual_score(today_path)
    scene_score = get_scene_score(today_path, yest_path)

    signals = DarveSignals(
        object_score=object_score,
        ritual_score=ritual_score,
        scene_score=scene_score,
        active_pooja_score=active_pooja_score
    )

    result = darve_decide(signals)

    return JSONResponse({
        "status": result.status,
        "confidence": result.confidence,
        "reasons": result.reasons
    })
