#!/usr/bin/env python3
"""
TripoSplat Stateless Bridge
============================
Image in → PLY/Splat out. No UI. No state.
Pattern: filmmaker_stateless_bridge.py

API:
  POST /api/generate   {image_path|image_b64, num_gaussians?, steps?, seed?}
  GET  /api/health
  GET  /api/methods     → bmad-design-methods.csv slice for TripoSplat
"""

import os
import sys
import json
import base64
import hashlib
import logging
from pathlib import Path
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from PIL import Image
import io

# ── paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
CKPTS = ROOT / "ckpts"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# ── device ─────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [TripoSplat] %(message)s")
log = logging.getLogger("triposplat_bridge")

# ── pipeline (loaded once at startup) ─────────────────────────────────────
log.info(f"Loading pipeline on {DEVICE}...")
sys.path.insert(0, str(ROOT))
from triposplat import TripoSplatPipeline

PIPE = TripoSplatPipeline(
    ckpt_path              = str(CKPTS / "diffusion_models/triposplat_fp16.safetensors"),
    decoder_path           = str(CKPTS / "vae/triposplat_vae_decoder_fp16.safetensors"),
    dinov3_path            = str(CKPTS / "clip_vision/dino_v3_vit_h.safetensors"),
    flux2_vae_encoder_path = str(CKPTS / "vae/flux2-vae.safetensors"),
    rmbg_path              = str(CKPTS / "background_removal/birefnet.safetensors"),
    device                 = DEVICE,
)
log.info("Pipeline ready.")

# ── FastAPI ────────────────────────────────────────────────────────────────
app = FastAPI(title="TripoSplat Bridge", version="1.0.0")


class GenerateRequest(BaseModel):
    image_path: str | None = None
    image_b64:  str | None = None
    num_gaussians: int = 65536
    steps: int = 20
    seed: int = 42
    output_format: str = "ply"


@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "model": "TripoSplat"}


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if not req.image_path and not req.image_b64:
        raise HTTPException(400, "Provide image_path or image_b64")

    # Load image
    if req.image_path:
        img = Image.open(req.image_path).convert("RGBA")
    else:
        raw = base64.b64decode(req.image_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGBA")

    # Run pipeline
    gen = torch.Generator(device=DEVICE).manual_seed(req.seed)
    prepared = PIPE.preprocess_image(img)
    cond     = PIPE.encode_image(prepared, generator=gen)
    out      = PIPE.sample_latent(cond, steps=req.steps, guidance_scale=3.0,
                                   generator=gen, show_progress=False)
    gaussian = PIPE.decode_latent(out["latent"], num_gaussians=req.num_gaussians)

    # Save outputs
    job_id  = uuid4().hex[:12]
    out_dir = OUTPUTS / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    ply_path = out_dir / "splat.ply"
    gaussian.save_ply(str(ply_path))

    result = {
        "job_id":        job_id,
        "ply_path":      str(ply_path),
        "num_gaussians": gaussian.get_xyz.shape[0],
        "device":        DEVICE,
    }

    if req.output_format == "splat":
        splat_path = out_dir / "splat.splat"
        gaussian.save_splat(str(splat_path))
        result["splat_path"] = str(splat_path)

    log.info(f"Generated {result['num_gaussians']:,} gaussians → {job_id}")
    return JSONResponse(result)


@app.get("/api/output/{job_id}/{filename}")
def download(job_id: str, filename: str):
    path = OUTPUTS / job_id / filename
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(path))


@app.get("/api/methods")
def methods():
    import csv
    methods_csv = ROOT.parent / "bmad-design-methods.csv"
    if not methods_csv.exists():
        raise HTTPException(404, "bmad-design-methods.csv not found")
    with open(methods_csv) as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if "triposplat" in r.get("slug", "").lower()]
    return {"methods": rows}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("TRIPOSPLAT_PORT", "7861"))
    log.info(f"TripoSplat Bridge → http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
