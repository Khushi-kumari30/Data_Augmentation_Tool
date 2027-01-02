"""API for the Interactive Multi-Modal Data Augmentation Tool.

Tabular upload, analysis, augmentation, and download are implemented here.
Image and audio files can be stored, then handed to those modules when they
define ``analyze`` and ``augment``. This file does not implement those modules.

Run from the repository root:

    .venv\\Scripts\\python -m uvicorn main:app --app-dir backend --port 8000
"""

from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from analyzers import tabular as tabular_analyzer
from augmenters.tabular import apply_augmentation
from modalities import audio as audio_analyzer
from modalities import audio as audio_augmenter
from modalities import image as image_analyzer
from modalities import image as image_augmenter
from utils.errors import DatasetError
from utils.file_handlers import (
    MAX_BYTES,
    load_tabular,
    remove_dataset_files,
    safe_filename,
    store_upload,
    validate_modality_file,
)
from utils.tabular_ops import class_counts, dataframe_records

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("augmentation")

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
SAMPLE_PATH = BACKEND_DIR / "sample_data" / "mixed_dataset.csv"
MAX_DATASETS = 30

DATASETS: dict[str, dict] = {}

app = FastAPI(title="Interactive Multi-Modal Data Augmentation Tool")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PRIVATE_FIELDS = {"path", "df", "augmented_df", "abs_path", "folder"}


def _public(value):
    """Remove server paths and dataframes from anything sent to the browser."""
    if isinstance(value, dict):
        return {str(key): _public(item) for key, item in value.items() if key not in PRIVATE_FIELDS}
    if isinstance(value, list):
        return [_public(item) for item in value]
    return value


def _remember(record: dict) -> None:
    DATASETS[record["id"]] = record
    overflow = list(DATASETS)[:-MAX_DATASETS]
    for dataset_id in overflow:
        DATASETS.pop(dataset_id, None)
        remove_dataset_files(dataset_id)


def _get_record(dataset_id: str) -> dict:
    record = DATASETS.get(dataset_id)
    if record is None:
        raise DatasetError("This dataset is no longer available. Upload the file again.")
    return record


def _delegate(module, function_name: str, modality: str):
    function = getattr(module, function_name, None)
    if function is None:
        raise HTTPException(
            status_code=501,
            detail=(
                f"The {modality} module is not available yet. "
                "That part of the project belongs to another teammate."
            ),
        )
    return function


@app.exception_handler(DatasetError)
async def handle_dataset_error(_request, exc: DatasetError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def handle_unexpected(_request, exc: Exception):
    logger.exception("Unexpected server error")
    return JSONResponse(
        status_code=500,
        content={"detail": "The dataset could not be processed. Check the file and the selected settings, then try again."},
    )


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/tabular")
def tabular_page():
    return FileResponse(FRONTEND_DIR / "tabular.html")


@app.get("/sample/mixed_dataset.csv")
def sample_dataset():
    if not SAMPLE_PATH.exists():
        raise DatasetError("The sample dataset is not available on this server.")
    return FileResponse(SAMPLE_PATH, media_type="text/csv", filename="mixed_dataset.csv")


@app.post("/upload")
async def upload(file: UploadFile = File(...), modality: str = Form("")):
    modality = modality.strip().lower()
    filename = safe_filename(file.filename or "")
    validate_modality_file(modality, filename)
    content = await file.read()
    if not content:
        raise DatasetError("The uploaded file is empty.")
    if len(content) > MAX_BYTES:
        raise DatasetError("This file is larger than 25 MB. Upload a smaller file.")

    dataset_id = uuid.uuid4().hex
    path = store_upload(dataset_id, filename, content)
    record = {
        "id": dataset_id,
        "modality": modality,
        "filename": filename,
        "size_bytes": len(content),
        "path": str(path),
        "load_messages": [],
        "df": None,
        "augmented_df": None,
        "augmented_meta": None,
    }
    try:
        if modality == "tabular":
            frame, messages = load_tabular(path)
            record["df"] = frame
            record["load_messages"] = messages
    except Exception:
        remove_dataset_files(dataset_id)
        raise

    _remember(record)
    return {
        "dataset_id": dataset_id,
        "modality": modality,
        "filename": filename,
        "size_kb": round(len(content) / 1024, 1),
        "messages": record["load_messages"],
    }


@app.get("/analyze/{dataset_id}")
def analyze(dataset_id: str, offset: int = 0, limit: int = 8):
    record = _get_record(dataset_id)
    if record["modality"] == "tabular":
        payload = tabular_analyzer.build_analysis(
            record["df"],
            record["filename"],
            record.get("load_messages") or [],
            offset,
            limit,
        )
        payload["dataset_id"] = dataset_id
        return _public(payload)

    module = image_analyzer if record["modality"] == "image" else audio_analyzer
    payload = _delegate(module, "analyze", record["modality"])(record)
    if isinstance(payload, dict):
        payload.setdefault("dataset_id", dataset_id)
        payload.setdefault("modality", record["modality"])
    return _public(payload)


@app.get("/preview/{dataset_id}")
def preview(dataset_id: str, offset: int = 0, limit: int = 8, which: str = "original"):
    record = _get_record(dataset_id)
    if record["modality"] != "tabular":
        raise DatasetError("Preview tables are available for tabular datasets.")
    if which not in {"original", "augmented"}:
        raise DatasetError("Choose either the original or the augmented preview.")
    frame = record["df"] if which == "original" else record.get("augmented_df")
    if frame is None:
        raise DatasetError("Generate an augmented dataset before previewing it.")
    safe_offset = max(0, offset)
    safe_limit = min(50, max(1, limit))
    return {
        "dataset_id": dataset_id,
        "which": which,
        "offset": safe_offset,
        "limit": safe_limit,
        "total": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "rows": dataframe_records(frame, safe_offset, safe_limit),
    }


@app.post("/augment/{dataset_id}")
def augment(dataset_id: str, body: dict):
    record = _get_record(dataset_id)
    if not isinstance(body, dict):
        raise DatasetError("Send the augmentation settings as JSON.")

    if record["modality"] != "tabular":
        module = image_augmenter if record["modality"] == "image" else audio_augmenter
        payload = _delegate(module, "augment", record["modality"])(record, body)
        return _public(payload)

    techniques = body.get("techniques")
    technique = body.get("technique")
    if technique and techniques:
        raise DatasetError("Send either technique or techniques, not both.")
    if techniques is not None:
        if not isinstance(techniques, list) or len(techniques) != 1:
            raise DatasetError("Apply one augmentation technique at a time.")
        technique = techniques[0]
    if not technique:
        raise DatasetError("Choose an augmentation technique.")

    params = body.get("params") or {}
    if not isinstance(params, dict):
        raise DatasetError("Technique settings must be a JSON object.")
    if body.get("target_column") and "target_column" not in params:
        params = {**params, "target_column": body["target_column"]}

    original = record["df"]
    technique_name, generated, changes, warnings = apply_augmentation(original, technique, params)
    combine = params.get("combine_with_original", True)
    if isinstance(combine, str):
        combine = combine.strip().lower() in {"1", "true", "yes", "on"}
    combine = bool(combine)
    final = (
        pd.concat([original, generated], ignore_index=True)
        if combine
        else generated.reset_index(drop=True)
    )
    record["augmented_df"] = final

    class_column = params.get("class_column") or params.get("target_column")
    if class_column not in original.columns:
        class_column = None
    highlight = params.get("columns") if isinstance(params.get("columns"), list) else None
    comparison = tabular_analyzer.build_comparison(
        original,
        final,
        len(generated),
        highlight,
        class_column,
    )
    comparison["output_mode"] = "combined" if combine else "generated_only"
    comparison["technique"] = technique_name
    if combine:
        changes.append(f"The result keeps all {len(original)} original rows and adds {len(generated)} generated rows.")
    else:
        changes.append(f"The result contains only the {len(generated)} generated rows.")

    before_distribution = class_counts(original[class_column]) if class_column else {}
    after_distribution = class_counts(final[class_column]) if class_column else {}
    record["augmented_meta"] = {"technique": technique_name, "warnings": warnings}
    return {
        "dataset_id": dataset_id,
        "technique": technique_name,
        "before": {
            "total_items": int(len(original)),
            "class_distribution": before_distribution,
        },
        "after": {
            "total_items": int(len(final)),
            "class_distribution": after_distribution,
        },
        "changes": changes,
        "warnings": warnings,
        "preview": dataframe_records(final, 0, 8),
        "original_preview": dataframe_records(original, 0, 8),
        "download_url": f"/download/{dataset_id}",
        "comparison": comparison,
    }


@app.delete("/augment/{dataset_id}")
def reset_augmentation(dataset_id: str):
    record = _get_record(dataset_id)
    if record["modality"] != "tabular":
        raise DatasetError("Reset is available after a tabular augmentation.")
    record["augmented_df"] = None
    record["augmented_meta"] = None
    return {"dataset_id": dataset_id, "reset": True}


@app.get("/download/{dataset_id}")
def download(dataset_id: str, file_format: str = Query("csv", alias="format")):
    record = _get_record(dataset_id)
    if record["modality"] != "tabular":
        function = _delegate(
            image_analyzer if record["modality"] == "image" else audio_analyzer,
            "download",
            record["modality"],
        )
        return function(record)

    frame = record.get("augmented_df")
    if frame is None:
        raise DatasetError("Generate an augmented dataset before downloading.")

    stem = Path(record["filename"]).stem or "dataset"
    chosen = file_format.strip().lower()
    if chosen == "csv":
        buffer = io.StringIO()
        frame.to_csv(buffer, index=False)
        filename = f"{stem}_augmented.csv"
        content = buffer.getvalue().encode("utf-8")
        media_type = "text/csv; charset=utf-8"
    elif chosen in {"xlsx", "excel"}:
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False, engine="openpyxl")
        filename = f"{stem}_augmented.xlsx"
        content = buffer.getvalue()
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        raise DatasetError("Choose csv or xlsx for the download format.")

    disposition = f"attachment; filename=\"{filename}\"; filename*=UTF-8''{quote(filename)}"
    return Response(content=content, media_type=media_type, headers={"Content-Disposition": disposition})


@app.get("/media/{dataset_id}/{file_path:path}")
def media(dataset_id: str, file_path: str):
    record = _get_record(dataset_id)
    if record["modality"] != "audio":
        raise DatasetError("Media streaming is only used for audio datasets.")
    function = _delegate(audio_analyzer, "stream", "audio")
    return function(record, file_path)


_assets = FRONTEND_DIR / "assets"
if _assets.exists():
    app.mount("/assets", StaticFiles(directory=_assets), name="assets")
