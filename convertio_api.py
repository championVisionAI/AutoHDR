"""
Light-weight implementation of a Convertio-like API for local HDR conversion.

Endpoints implemented:
- POST /convert            : start a conversion (body: json with input/file/url/base64)
- POST /upload             : direct multipart file upload to start conversion
- GET  /status/{id}        : get conversion status
- GET  /result/{id}        : download the converted file (first .hdr found)
- DELETE /convert/{id}     : delete/cancel conversion and files
- GET  /conversions       : list recent conversions

This implementation saves inputs under `conversions/{uuid}/` and runs
the project's `test_real.py` script as a subprocess to produce outputs
under `conversions/{uuid}/output/`.

Notes:
- `test_real.py` must be runnable via the same Python interpreter and accept
  `--test_imgs` and `--output_path` arguments (this project already uses them).
- This is intended as a local helper during development, not a production-grade
  conversion service.
"""
from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from typing import Optional, Dict, Any, List
from pydantic import BaseModel
import uuid
import os
from pathlib import Path
import subprocess
import sys
import base64
import urllib.request
import shutil
import json

app = FastAPI(title="Local Convertio-like API")

PROJECT_ROOT = Path(__file__).resolve().parent
CONVERSIONS_DIR = PROJECT_ROOT / "conversions"
CONVERSIONS_DIR.mkdir(exist_ok=True)

# In-memory store of conversions. For production persist to DB.
conversions: Dict[str, Dict[str, Any]] = {}


class ConvertRequest(BaseModel):
    apikey: Optional[str] = None
    input: Optional[str] = "url"  # url | raw | base64 | upload
    file: Optional[str] = None  # url or base64 content (when input != upload)
    filename: Optional[str] = None
    outputformat: Optional[str] = "hdr"
    options: Optional[Dict[str, Any]] = None


def safe_filename(name: str) -> str:
    # very simple sanitizer
    return os.path.basename(name)


def start_conversion_process(conv_id: str, input_dir: Path, output_dir: Path):
    """Run the conversion by invoking the project's conversion script.
    This function is run in a background task.
    """
    conversions[conv_id]["status"] = "processing"
    try:
        # Ensure output dir exists
        output_dir.mkdir(parents=True, exist_ok=True)

        python_exe = sys.executable
        script = PROJECT_ROOT / "test_real.py"
        if not script.exists():
            raise FileNotFoundError(f"Conversion script not found: {script}")

        cmd = [python_exe, str(script), "--test_imgs", str(input_dir), "--output_path", str(output_dir)]

        # Run synchronously; background task will not block the server main thread
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))

        # mark finished and list outputs
        out_files = list(output_dir.glob("*.hdr"))
        conversions[conv_id]["status"] = "finished"
        conversions[conv_id]["outputs"] = [str(p) for p in out_files]
    except subprocess.CalledProcessError as e:
        conversions[conv_id]["status"] = "error"
        conversions[conv_id]["error"] = f"conversion process failed: {e}"
    except Exception as e:
        conversions[conv_id]["status"] = "error"
        conversions[conv_id]["error"] = str(e)


@app.post("/convert")
async def convert(req: ConvertRequest, background: BackgroundTasks):
    """Start a new conversion.

    - If `input` is `url`, `file` should be a URL and will be downloaded.
    - If `input` is `base64` or `raw`, `file` should be the base64 string.
    - If `input` is `upload`, use the `/upload` endpoint instead.
    """
    conv_id = uuid.uuid4().hex
    conv_dir = CONVERSIONS_DIR / conv_id
    input_dir = conv_dir / "input"
    output_dir = conv_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)

    # record metadata
    conversions[conv_id] = {
        "status": "queued",
        "input": req.input,
        "outputformat": req.outputformat,
        "filename": req.filename,
        "options": req.options,
        "outputs": [],
    }

    # handle different input types
    fname = req.filename or f"input_{conv_id}"
    fname = safe_filename(fname)
    saved_path = input_dir / fname

    try:
        if req.input in (None, "url"):
            if not req.file:
                raise HTTPException(status_code=400, detail="file (url) is required for input=url")
            # download
            urllib.request.urlretrieve(req.file, str(saved_path))
        elif req.input in ("base64", "raw"):
            if not req.file:
                raise HTTPException(status_code=400, detail="file (base64 content) is required for input=base64/raw")
            data = base64.b64decode(req.file)
            with saved_path.open("wb") as f:
                f.write(data)
        else:
            raise HTTPException(status_code=400, detail="unsupported input type for /convert; use /upload for multipart uploads")
    except Exception as e:
        # cleanup on error
        shutil.rmtree(conv_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))

    # start background conversion
    conversions[conv_id]["status"] = "started"
    background.add_task(start_conversion_process, conv_id, input_dir, output_dir)

    return {"id": conv_id, "status": "started"}


@app.post("/upload")
async def upload_and_convert(file: UploadFile = File(...), background: BackgroundTasks = None):
    """Direct multipart upload for conversion. Returns conversion id and starts conversion in background."""
    if not file:
        raise HTTPException(status_code=400, detail="file is required")

    conv_id = uuid.uuid4().hex
    conv_dir = CONVERSIONS_DIR / conv_id
    input_dir = conv_dir / "input"
    output_dir = conv_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)

    safe_name = safe_filename(file.filename or f"upload_{conv_id}")
    target = input_dir / safe_name
    try:
        with target.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    finally:
        try:
            file.file.close()
        except Exception:
            pass

    conversions[conv_id] = {"status": "started", "inputs": [str(target)], "outputs": []}
    # schedule conversion
    if background is None:
        # fallback: run synchronously (not recommended)
        start_conversion_process(conv_id, input_dir, output_dir)
    else:
        background.add_task(start_conversion_process, conv_id, input_dir, output_dir)

    return {"id": conv_id, "status": "started"}


@app.get("/status/{conv_id}")
async def status(conv_id: str):
    info = conversions.get(conv_id)
    if not info:
        raise HTTPException(status_code=404, detail="conversion not found")
    return info


@app.get("/result/{conv_id}")
async def result(conv_id: str):
    info = conversions.get(conv_id)
    if not info:
        raise HTTPException(status_code=404, detail="conversion not found")
    if info.get("status") != "finished":
        raise HTTPException(status_code=409, detail=f"conversion not finished (status={info.get('status')})")

    outputs = info.get("outputs") or []
    if not outputs:
        raise HTTPException(status_code=404, detail="no output files found")

    # return the first .hdr file as FileResponse
    first = Path(outputs[0])
    if not first.exists():
        raise HTTPException(status_code=404, detail="output file missing on disk")
    return FileResponse(path=str(first), filename=first.name, media_type="application/octet-stream")


@app.delete("/convert/{conv_id}")
async def delete(conv_id: str):
    info = conversions.pop(conv_id, None)
    conv_dir = CONVERSIONS_DIR / conv_id
    shutil.rmtree(conv_dir, ignore_errors=True)
    return {"id": conv_id, "deleted": True}


@app.get("/conversions")
async def list_conversions():
    return {"conversions": [{"id": k, **v} for k, v in conversions.items()]}
