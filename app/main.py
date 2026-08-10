from __future__ import annotations

import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .eeg_converter import convert_package_zip


app = FastAPI(title="EEG to EDF Service", version="0.2.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/convert-to-edf")
async def convert_to_edf(package: UploadFile = File(...)) -> FileResponse:
    if not package.filename:
        raise HTTPException(status_code=400, detail="A ZIP file upload is required")

    if not package.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="The upload must be a .zip package containing the EEG files")

    try:
        result = convert_package_zip(package.file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive wrapper for unexpected failures
        raise HTTPException(status_code=500, detail="Failed to convert the uploaded EEG package") from exc
    finally:
        await package.close()

    return FileResponse(
        path=result.edf_path,
        filename="converted.edf",
        media_type="application/octet-stream",
        background=BackgroundTask(shutil.rmtree, result.temp_dir, ignore_errors=True),
    )
