"""Save uploads and load tabular files.

Image and audio files are stored only. Their modules decide how to read them.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pandas as pd

from utils.errors import DatasetError

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_TEMP = PROJECT_ROOT / "temp_storage"
MAX_BYTES = 25 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "tabular": {".csv", ".xlsx", ".xls"},
    "image": {".zip", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"},
    "audio": {".zip", ".wav", ".mp3", ".ogg", ".flac", ".m4a"},
}


def temp_root() -> Path:
    root = Path(os.environ.get("TABULAR_TEMP_DIR", DEFAULT_TEMP))
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_filename(name: str) -> str:
    base = Path(name or "dataset").name.replace("\\", "_").replace("/", "_")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return (cleaned or "dataset")[:120]


def extension_of(filename: str) -> str:
    return Path(safe_filename(filename)).suffix.lower()


def validate_modality_file(modality: str, filename: str) -> str:
    if modality not in ALLOWED_EXTENSIONS:
        raise DatasetError("Choose a modality of tabular, image, or audio.")
    extension = extension_of(filename)
    allowed = ALLOWED_EXTENSIONS[modality]
    if extension not in allowed:
        if modality == "tabular":
            raise DatasetError("Upload a CSV (.csv) or Excel (.xlsx or .xls) file.")
        allowed_text = ", ".join(sorted(allowed))
        raise DatasetError(f"This file type is not accepted for {modality}. Use one of: {allowed_text}.")
    return extension


def store_upload(dataset_id: str, filename: str, content: bytes) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
        raise DatasetError("The dataset id is not valid.")
    folder = temp_root() / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_filename(filename)
    path.write_bytes(content)
    return path


def remove_dataset_files(dataset_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
        return
    shutil.rmtree(temp_root() / dataset_id, ignore_errors=True)


def _prepare_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    messages = []
    if df is None or df.shape[1] == 0:
        raise DatasetError("The file has no columns. Include a header row and try again.")

    renamed = []
    seen: dict[str, int] = {}
    changed = False
    for column in df.columns:
        name = str(column).strip() or "column"
        if name in seen:
            seen[name] += 1
            renamed.append(f"{name}_{seen[name]}")
            changed = True
        else:
            seen[name] = 0
            renamed.append(name)
    df = df.copy()
    df.columns = renamed
    if changed:
        messages.append("Duplicate column names were renamed so every column stays distinct.")

    empty_unnamed = [
        column
        for column in df.columns
        if str(column).startswith("Unnamed") and df[column].isna().all()
    ]
    if empty_unnamed:
        df = df.drop(columns=empty_unnamed)
        messages.append("Empty unnamed columns created by a trailing comma were ignored.")

    if df.shape[1] == 0 or len(df) == 0:
        raise DatasetError("The dataset has column names but no data rows.")
    return df, messages


def load_tabular(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV or Excel file. The file on disk is never modified."""
    extension = path.suffix.lower()
    messages: list[str] = []
    try:
        if extension == ".csv":
            df = _read_csv(path)
        elif extension == ".xlsx":
            df, sheet_messages = _read_excel(path, "openpyxl")
            messages.extend(sheet_messages)
        elif extension == ".xls":
            df, sheet_messages = _read_excel(path, "xlrd")
            messages.extend(sheet_messages)
        else:
            raise DatasetError("Upload a CSV (.csv) or Excel (.xlsx or .xls) file.")
    except DatasetError:
        raise
    except ImportError:
        raise DatasetError(
            "Excel .xls files need the xlrd package. Save the file as .xlsx or .csv and upload it again."
        ) from None
    except Exception:
        raise DatasetError(
            "The file could not be read. Check that it is a valid CSV or Excel workbook and that the first row contains column names."
        ) from None

    df, column_messages = _prepare_columns(df)
    messages.extend(column_messages)
    return df, messages


def _read_csv(path: Path) -> pd.DataFrame:
    last_decode_error = False
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            last_decode_error = False
            break
        except UnicodeDecodeError:
            last_decode_error = True
            continue
        except pd.errors.EmptyDataError:
            raise DatasetError("The CSV file has no rows or columns.") from None
        except pd.errors.ParserError:
            raise DatasetError(
                "The CSV file could not be parsed. Check that values are separated by commas and that quotes are closed."
            ) from None
    else:
        frame = None

    if frame is None and last_decode_error:
        raise DatasetError("The file encoding is not supported. Save the CSV as UTF-8 and try again.")
    if frame is None:
        raise DatasetError("The CSV file could not be read.")

    if frame.shape[1] == 1 and ";" in str(frame.columns[0]):
        frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    return frame


def _read_excel(path: Path, engine: str) -> tuple[pd.DataFrame, list[str]]:
    messages = []
    workbook = pd.ExcelFile(path, engine=engine)
    if not workbook.sheet_names:
        raise DatasetError("The Excel file has no worksheets.")
    sheet = workbook.sheet_names[0]
    frame = pd.read_excel(workbook, sheet_name=sheet)
    if len(workbook.sheet_names) > 1:
        messages.append(
            f"Loaded the first worksheet, '{sheet}'. The other worksheets were not changed."
        )
    return frame, messages
