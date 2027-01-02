"""Connects the image and audio modules to the API in main.py.

main.py expects each module to offer analyze(record), augment(record, body),
download(record) and (audio only) stream(record, path). The teammates' code uses
folder-based functions instead, so this file translates between the two.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

from fastapi.responses import FileResponse

from analyzers.audio import analyze_audio
from analyzers.image import analyze_images
from augmenters.audio import augment_audio
from augmenters.image import augment_images
from utils.errors import DatasetError

MAX_FILES = 2000
MAX_UNPACKED_BYTES = 300 * 1024 * 1024


def _input_folder(record: dict) -> Path:
    """Unpack the upload once and return the folder that holds the class folders."""
    upload = Path(record["path"])
    folder = upload.parent / "input"
    if not folder.exists():
        try:
            folder.mkdir()
            if upload.suffix.lower() == ".zip":
                _unzip(upload, folder)
            else:
                shutil.copy2(upload, folder / upload.name)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    # "mydata.zip -> mydata/cats, mydata/dogs": step into the wrapper folder.
    entries = [p for p in folder.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir() and any(p.is_dir() for p in entries[0].iterdir()):
        return entries[0]
    return folder


def _unzip(archive_path: Path, target: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [
                m for m in archive.infolist()
                if not m.is_dir()
                and "__MACOSX" not in m.filename
                and not Path(m.filename).name.startswith("._")
            ]
            if len(members) > MAX_FILES:
                raise DatasetError(f"The ZIP holds more than {MAX_FILES} files.")
            if sum(m.file_size for m in members) > MAX_UNPACKED_BYTES:
                raise DatasetError("The ZIP is larger than 300 MB when unpacked.")
            for member in members:
                archive.extract(member, target)  # extract() blocks "../" paths
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError):
        raise DatasetError("The ZIP file is damaged or password protected.") from None


def _output_folder(record: dict) -> Path:
    # The folder name must be the dataset id: it is used in download and media URLs.
    return Path(record["path"]).parent / "output" / record["id"]


def _augment(function, record: dict, body: dict) -> dict:
    techniques = body.get("techniques")
    if not isinstance(techniques, list) or not techniques:
        raise DatasetError("Choose at least one augmentation technique.")
    source = _input_folder(record)
    output = _output_folder(record)
    output.parent.mkdir(exist_ok=True)
    result = function(str(source), str(output), techniques, body.get("params") or {})
    if not result.get("download_url"):
        raise DatasetError(" ".join(result.get("changes") or ["Augmentation failed."]))
    # Do not show server folder paths in the browser.
    result["changes"] = [c for c in result["changes"] if not c.startswith("Created archive at")]
    return result


def _download(record: dict) -> FileResponse:
    archive = Path(str(_output_folder(record)) + ".zip")
    if not archive.exists():
        raise DatasetError("Generate an augmented dataset before downloading.")
    stem = Path(record["filename"]).stem or "dataset"
    return FileResponse(archive, media_type="application/zip", filename=f"{stem}_augmented.zip")


def _stream(record: dict, file_path: str) -> FileResponse:
    root = _output_folder(record).resolve()
    target = (root / file_path).resolve()
    if root not in target.parents or not target.is_file():
        raise DatasetError("That audio clip was not found.")
    return FileResponse(target)


image = SimpleNamespace(
    analyze=lambda record: analyze_images(str(_input_folder(record)), record["id"]),
    augment=lambda record, body: _augment(augment_images, record, body),
    download=_download,
)

audio = SimpleNamespace(
    analyze=lambda record: analyze_audio(str(_input_folder(record)), record["id"]),
    augment=lambda record, body: _augment(augment_audio, record, body),
    download=_download,
    stream=_stream,
)
