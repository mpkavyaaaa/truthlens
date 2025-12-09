import io
import os
import tempfile
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# ---------------- CONFIG ----------------

MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# -------------- FASTAPI APP --------------

app = FastAPI(title="Face Deepfake Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in prod, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------- LOAD MODEL --------------

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


class FrameResult(BaseModel):
    index: int
    fake_score: float
    real_score: float


class DetectionResponse(BaseModel):
    media_type: str
    fake_score: float
    real_score: float
    verdict: str
    model_name: str
    frame_results: Optional[List[FrameResult]] = None


def _get_fake_real_indices():
    """
    Decide which logit index is 'fake' and which is 'real'.
    Fallback: 0 = real, 1 = fake.
    """
    id2label = getattr(model.config, "id2label", {})
    fake_idx = None
    real_idx = None

    for idx, label in id2label.items():
        s = str(label).lower()
        if fake_idx is None and any(k in s for k in ["fake", "ai", "generated", "deepfake"]):
            fake_idx = idx
        if real_idx is None and any(k in s for k in ["real", "human", "photo", "natural"]):
            real_idx = idx

    if fake_idx is None or real_idx is None:
        # Most common: 0 = real, 1 = fake
        real_idx, fake_idx = 0, 1

    return fake_idx, real_idx


FAKE_IDX, REAL_IDX = _get_fake_real_indices()


# -------------- CORE CLASSIFICATION --------------

def classify_pil_image(image: Image.Image):
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1)[0]

    fake_score = float(probs[FAKE_IDX].item())
    real_score = float(probs[REAL_IDX].item())
    return fake_score, real_score


def classify_image_bytes(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes))
    return classify_pil_image(image)


def sample_video_frames(path: str, num_frames: int = 16):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total == 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, num=min(num_frames, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames


def verdict_from_scores(fake_score: float, real_score: float) -> str:
    """
    Thresholds we will tune later. For now:
      - fake >= 0.7 -> Likely AI
      - fake <= 0.3 and real >= 0.6 -> Likely Real
      - Else -> Uncertain / Mixed
    """
    margin = fake_score - real_score

    if fake_score >= 0.7 and margin >= 0.1:
        return "Likely AI-generated"

    if fake_score <= 0.3 and real_score >= 0.6 and margin <= -0.05:
        return "Likely Real"

    return "Uncertain / Mixed"


# -------------- ROUTES --------------

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "message": "Face deepfake detector backend running",
        "model": MODEL_NAME,
        "device": DEVICE,
    }


@app.post("/api/detect", response_model=DetectionResponse)
async def detect(
    media_type: str = Form(..., description="image or video"),
    file: UploadFile = File(...),
):
    filename = file.filename or "uploaded"
    content = await file.read()

    if media_type not in {"image", "video"}:
        media_type = "image" if filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) else "video"

    # ----- IMAGE -----
    if media_type == "image":
        fake_score, real_score = classify_image_bytes(content)
        verdict = verdict_from_scores(fake_score, real_score)

        return DetectionResponse(
            media_type="image",
            fake_score=fake_score,
            real_score=real_score,
            verdict=verdict,
            model_name=MODEL_NAME,
        )

    # ----- VIDEO -----
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        frames = sample_video_frames(tmp_path, num_frames=16)
        frame_results: List[FrameResult] = []
        fake_scores = []
        real_scores = []

        for idx, frame in enumerate(frames):
            f_score, r_score = classify_pil_image(frame)
            fake_scores.append(f_score)
            real_scores.append(r_score)
            frame_results.append(FrameResult(index=idx, fake_score=f_score, real_score=r_score))

        if not fake_scores:
            raise ValueError("No frames could be read from the video.")

        fake_avg = float(sum(fake_scores) / len(fake_scores))
        real_avg = float(sum(real_scores) / len(real_scores))
        verdict = verdict_from_scores(fake_avg, real_avg)

        return DetectionResponse(
            media_type="video",
            fake_score=fake_avg,
            real_score=real_avg,
            verdict=verdict,
            model_name=MODEL_NAME,
            frame_results=frame_results,
        )
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
