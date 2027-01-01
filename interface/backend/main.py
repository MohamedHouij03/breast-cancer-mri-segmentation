"""BreastSeg local API: segments uploaded breast MRI slices with the trained PyTorch model.

Run (from this folder):  python -m uvicorn main:app --host 127.0.0.1 --port 8000
Images are processed in memory only: nothing is written to disk or sent anywhere else.
"""
from __future__ import annotations

import base64
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from inference import load_segmenter

BACKEND_DIR = Path(__file__).resolve().parent
REPO_DIR = BACKEND_DIR.parents[1]
MODEL_PATH = Path(os.environ.get("BREASTSEG_MODEL_PATH", REPO_DIR / "training" / "results" / "final_model" / "best.pt"))
FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_SIDE, MAX_SIDE = 16, 4096

log = logging.getLogger("uvicorn.error")       # messages appear in the uvicorn console
state: dict = {"segmenter": None, "message": None}


def load_model() -> None:
    try:
        seg = load_segmenter(MODEL_PATH)
        state["segmenter"], state["message"] = seg, None
        s = seg.settings
        log.info("Model loaded from %s", MODEL_PATH)
        log.info("  %s | loss %s | epoch %s | input %d x %d (H x W), %s | threshold %.2f | device %s",
                 s.title, s.loss, s.epoch, s.height, s.width, s.normalization, s.threshold, seg.device)
    except FileNotFoundError:
        state["segmenter"] = None
        state["message"] = "No trained model is installed yet."
        log.warning("No model file at %s: segmentation is disabled.", MODEL_PATH)
    except Exception as exc:  # a damaged or incompatible file must not stop the service
        state["segmenter"] = None
        state["message"] = "The model file could not be loaded."
        log.error("Could not load %s: %s", MODEL_PATH, exc)


def disable_power_throttling() -> None:
    """Windows may run a background process in "efficiency mode", which made inference about ten times slower
    (about 4 s instead of 0.1 to 0.3 s per slice). Ask Windows not to slow down this service."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        setting = PowerThrottlingState(1, 0x1, 0x0)     # execution-speed throttling: off
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        process = wintypes.HANDLE(kernel32.GetCurrentProcess())
        ok = kernel32.SetProcessInformation(process, 4, ctypes.byref(setting), ctypes.sizeof(setting))  # 4: throttling
    except Exception:                                   # only a speed setting: never stop the service for it
        ok = False
    if not ok:
        log.warning("Windows power throttling could not be disabled: inference may be slower.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    disable_power_throttling()
    load_model()
    yield


app = FastAPI(title="BreastSeg API", version="1.0.0", lifespan=lifespan)
app.add_middleware(  # only the local development server (npm run dev) needs cross-origin access
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/model")
def model_status() -> dict:
    seg = state["segmenter"]
    if seg is None:
        return {"ready": False, "name": None, "message": state["message"]}
    s = seg.settings
    details = {"title": s.title, "architecture": s.arch, "loss": s.loss, "epoch": s.epoch,
               "input_size": [s.height, s.width], "normalization": s.normalization, "threshold": s.threshold,
               "device": str(seg.device)}
    return {"ready": True, "name": seg.name, "message": None, "details": details}


@app.post("/api/segment")
def segment(file: UploadFile = File(...)) -> dict:
    seg = state["segmenter"]
    if seg is None:
        raise HTTPException(503, state["message"] or "The segmentation model is not available.")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image is larger than 20 MB.")
    if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise HTTPException(415, "Only PNG and JPEG images are supported.")
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise HTTPException(400, "The image could not be read. The file may be damaged.")
    h, w = gray.shape
    if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
        raise HTTPException(400, f"Image size {w} x {h} is outside the supported range ({MIN_SIDE} to {MAX_SIDE} pixels).")

    t0 = time.perf_counter()
    mask = seg.predict(gray)
    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    ok, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise HTTPException(500, "The mask could not be encoded.")
    area = int(mask.sum())
    return {
        "mask_png": base64.b64encode(png.tobytes()).decode("ascii"),
        "width": w,
        "height": h,
        "area_px": area,
        "area_fraction": area / float(h * w),
        "model_name": seg.name,
        "inference_ms": elapsed_ms,
    }


# The built interface (npm run build) is served from the same address, after the API routes.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
