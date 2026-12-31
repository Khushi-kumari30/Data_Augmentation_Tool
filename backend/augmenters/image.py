"""Image augmentation for the dataset augmentation API.

`augment_images` writes originals and augmented copies, builds a ZIP archive,
and returns the JSON object defined for ``POST /augment/{dataset_id}``.
``dataset_id`` is the output folder name; the route can overwrite it when the
real UUID is known. ``download_url`` follows ``/download/{dataset_id}``.
"""

from __future__ import annotations

import base64
import io
import math
import os
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_TECHNIQUES = (
    "rotate",
    "hflip",
    "vflip",
    "zoom",
    "translate",
    "brightness",
    "contrast",
    "noise",
)
PREVIEW_LIMIT = 8
THUMBNAIL_SIZE = (256, 256)
MAX_COPIES_PER_IMAGE = 30

DEFAULT_ROTATION_LIMIT = 90.0
DEFAULT_ZOOM_LIMIT = 0.25
DEFAULT_TRANSLATE_LIMIT = 0.15
DEFAULT_BRIGHTNESS_LIMIT = 0.3
DEFAULT_CONTRAST_LIMIT = 0.3
DEFAULT_NOISE_STD = 0.08
DEFAULT_COPIES = 1
DEFAULT_SEED = 42


def augment_images(
    input_folder: str,
    output_folder: str,
    techniques: list[str],
    params: dict,
) -> dict:
    """Augment a folder of images and return the ``POST /augment/{dataset_id}`` payload.

    Each selected technique generates its own augmented output under
    ``augmented/<class>/`` (named ``<stem>_<technique><ext>``). Original bytes
    are copied under ``originals/<class>/``. A ZIP archive is saved at
    ``{output_folder}.zip``.
    """
    try:
        return _augment_images(input_folder, output_folder, techniques, params)
    except Exception as exc:  # noqa: BLE001 - API callers need a payload, not a crash
        dataset_id = _dataset_id(output_folder)
        return _result(
            dataset_id=dataset_id,
            before_total=0,
            before_dist={},
            after_total=0,
            after_dist={},
            changes=[f"Image augmentation failed: {exc}"],
            preview=[],
            download_url="",
        )


def _augment_images(
    input_folder: str,
    output_folder: str,
    techniques: list[str],
    params: dict,
) -> dict:
    dataset_id = _dataset_id(output_folder)
    changes: list[str] = []

    source, source_error = _as_directory(input_folder, "input_folder")
    if source_error:
        return _failure(dataset_id, [source_error])
    destination, destination_error = _as_directory(output_folder, "output_folder")
    if destination_error:
        return _failure(dataset_id, [destination_error])

    assert source is not None and destination is not None
    if not source.exists():
        return _failure(dataset_id, [f"Input directory does not exist: {source}"])
    if not source.is_dir():
        return _failure(dataset_id, [f"Input path is not a directory: {source}"])

    try:
        source_resolved = source.resolve()
        destination_resolved = destination.resolve()
    except OSError as exc:
        return _failure(dataset_id, [f"Could not resolve dataset paths: {exc}"])

    if destination_resolved == source_resolved or source_resolved in destination_resolved.parents:
        return _failure(
            dataset_id,
            ["output_folder must be a different directory outside input_folder"],
        )

    selected, technique_notes = _normalize_techniques(techniques)
    settings, param_notes = _normalize_params(params)
    changes.extend(technique_notes)
    changes.extend(param_notes)

    try:
        _reset_output(destination)
    except OSError as exc:
        return _failure(dataset_id, [f"Could not prepare output directory: {exc}"])

    scan_errors: list[str] = []
    image_paths = list(_iter_image_files(source, scan_errors))
    if scan_errors:
        changes.append(
            f"Could not access {_count_phrase(len(scan_errors), 'path')} while scanning the dataset"
        )
    if not image_paths:
        changes.append("No images found in the input directory")
        download_url = _write_zip(destination, changes)
        return _result(
            dataset_id=dataset_id,
            before_total=0,
            before_dist={},
            after_total=0,
            after_dist={},
            changes=changes,
            preview=[],
            download_url=download_url,
        )

    before_counts: Counter = Counter()
    after_counts: Counter = Counter()
    copied = 0
    generated = 0
    corrupted = 0
    failed = 0
    previews: list[dict] = []
    copies = int(settings["copies_per_image"])
    base_seed = int(settings["seed"])

    random.seed(base_seed)
    np.random.seed(base_seed % (2**32))

    for file_index, image_path in enumerate(image_paths):
        label, relative = _class_parts(source, image_path)
        loaded = _load_rgb(image_path)
        if loaded is None:
            corrupted += 1
            continue

        image, array = loaded
        height, width = int(array.shape[0]), int(array.shape[1])
        before_counts[label] += 1

        original_dest = _unique_path(destination / "originals" / relative)
        try:
            original_dest.parent.mkdir(parents=True, exist_ok=True)
            if original_dest.resolve() == image_path.resolve():
                raise OSError("refusing to overwrite the source image")
            shutil.copy2(image_path, original_dest)
        except OSError:
            failed += 1
            before_counts[label] -= 1
            continue
        copied += 1
        after_counts[label] += 1

        if not selected or copies == 0:
            continue

        for tech_index, technique in enumerate(selected):
            for copy_index in range(copies):
                seed = base_seed + file_index * 10007 + tech_index * 101 + copy_index
                try:
                    augmented = _apply_single_technique(
                        array,
                        technique,
                        settings,
                        seed,
                        height,
                        width,
                    )
                except Exception:  # noqa: BLE001 - keep going when one copy cannot be built
                    failed += 1
                    continue

                suffix_num = f"_{copy_index + 1}" if copies > 1 else ""
                filename = f"{image_path.stem}_{technique}{suffix_num}{image_path.suffix.lower()}"
                augmented_dest = _unique_path(destination / "augmented" / relative.parent / filename)
                try:
                    augmented_dest.parent.mkdir(parents=True, exist_ok=True)
                    _save_array(augmented, augmented_dest)
                except OSError:
                    failed += 1
                    continue
                generated += 1
                after_counts[label] += 1
                if len(previews) < PREVIEW_LIMIT:
                    previews.append(
                        {
                            "label": f"{label} ({technique})",
                            "original": _data_url(image),
                            "augmented": _data_url(
                                Image.fromarray(np.ascontiguousarray(augmented[:, :, :3]))
                            ),
                        }
                    )

    if corrupted:
        changes.append(f"Skipped {_count_phrase(corrupted, 'corrupted or unreadable image')}")
    if failed:
        changes.append(
            "Failed to process "
            + _count_phrase(failed, "image or augmented copy", "images or augmented copies")
        )
    changes.append(f"Copied {copied} original images into originals/")
    if selected and copies > 0:
        applied = ", ".join(_technique_descriptions(selected, settings))
        changes.append(f"Applied {applied}")
        changes.append(
            f"Generated {_count_phrase(generated, 'augmented image')} "
            f"({len(selected)} technique(s) x {copies} per image, seed={base_seed})"
        )
    else:
        changes.append("No augmentation techniques were applied")

    download_url = _write_zip(destination, changes)
    return _result(
        dataset_id=dataset_id,
        before_total=sum(before_counts.values()),
        before_dist=before_counts,
        after_total=sum(after_counts.values()),
        after_dist=after_counts,
        changes=changes,
        preview=previews,
        download_url=download_url,
    )


def _as_directory(folder_path: object, label: str) -> tuple[Path | None, str | None]:
    if isinstance(folder_path, bytes) or not isinstance(folder_path, (str, os.PathLike)):
        return None, f"{label} must be a directory path."
    raw = os.fspath(folder_path)
    if not isinstance(raw, str) or not raw.strip():
        return None, f"{label} must be a directory path."
    try:
        return Path(os.path.normpath(raw)).expanduser(), None
    except (OSError, ValueError) as exc:
        return None, f"{label} is invalid: {exc}"


def _dataset_id(folder_path: object) -> str:
    try:
        raw = os.fspath(folder_path) if isinstance(folder_path, (str, os.PathLike)) else ""
        name = Path(os.path.normpath(raw)).name if isinstance(raw, str) else ""
    except (TypeError, ValueError, OSError):
        return ""
    return name or "dataset"


def _normalize_techniques(techniques: object) -> tuple[list[str], list[str]]:
    notes: list[str] = []
    if techniques is None:
        return [], []
    if isinstance(techniques, str) or not isinstance(techniques, (list, tuple)):
        return [], ["techniques must be a list of technique names; none were applied."]

    selected: list[str] = []
    unknown: list[str] = []
    for technique in techniques:
        if not isinstance(technique, str):
            unknown.append(repr(technique))
            continue
        name = technique.strip().lower()
        if name in SUPPORTED_TECHNIQUES and name not in selected:
            selected.append(name)
        elif name and name not in SUPPORTED_TECHNIQUES:
            unknown.append(name)
    if unknown:
        notes.append("Ignored unsupported technique(s): " + ", ".join(unknown))
    selected.sort(key=SUPPORTED_TECHNIQUES.index)
    return selected, notes


def _normalize_params(params: object) -> tuple[dict, list[str]]:
    notes: list[str] = []
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        notes.append("params must be an object; default augmentation settings were used.")
        params = {}

    rotation = _parse_limit(
        params.get("rotation_limit", DEFAULT_ROTATION_LIMIT),
        "rotation_limit",
        DEFAULT_ROTATION_LIMIT,
        0.0,
        180.0,
        notes,
        supplied="rotation_limit" in params,
    )
    zoom = _parse_scalar(
        params.get("zoom_limit", DEFAULT_ZOOM_LIMIT),
        "zoom_limit",
        DEFAULT_ZOOM_LIMIT,
        0.0,
        0.9,
        notes,
        supplied="zoom_limit" in params,
    )
    translate = _parse_scalar(
        params.get("translate_limit", DEFAULT_TRANSLATE_LIMIT),
        "translate_limit",
        DEFAULT_TRANSLATE_LIMIT,
        0.0,
        0.5,
        notes,
        supplied="translate_limit" in params,
    )
    brightness = _parse_fraction(
        params.get("brightness_limit", DEFAULT_BRIGHTNESS_LIMIT),
        "brightness_limit",
        DEFAULT_BRIGHTNESS_LIMIT,
        notes,
        supplied="brightness_limit" in params,
    )
    contrast = _parse_fraction(
        params.get("contrast_limit", DEFAULT_CONTRAST_LIMIT),
        "contrast_limit",
        DEFAULT_CONTRAST_LIMIT,
        notes,
        supplied="contrast_limit" in params,
    )
    noise_std = _parse_scalar(
        params.get("noise_std", DEFAULT_NOISE_STD),
        "noise_std",
        DEFAULT_NOISE_STD,
        0.01,
        1.0,
        notes,
        supplied="noise_std" in params,
    )
    copies = _parse_copies(
        params.get("copies_per_image", DEFAULT_COPIES),
        notes,
        "copies_per_image" in params,
    )
    seed = _parse_seed(params.get("seed", DEFAULT_SEED), notes, "seed" in params)
    return {
        "rotation_limit": rotation,
        "zoom_limit": float(zoom),
        "translate_limit": float(translate),
        "brightness_limit": brightness,
        "contrast_limit": contrast,
        "noise_std": float(noise_std),
        "copies_per_image": copies,
        "seed": seed,
    }, notes


def _parse_limit(value, name, default, minimum, maximum, notes, supplied):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        low = _parse_scalar(value[0], name, None, minimum, maximum, notes, supplied=True)
        high = _parse_scalar(value[1], name, None, minimum, maximum, notes, supplied=True)
        if low is None or high is None:
            notes.append(f"Invalid {name}; using default {default}.")
            return default
        return (low, high) if low <= high else (high, low)
    parsed = _parse_scalar(value, name, default, minimum, maximum, notes, supplied)
    return default if parsed is None else parsed


def _parse_fraction(value, name: str, default: float, notes: list[str], supplied: bool):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 1.0 < value <= 100.0:
        scaled = round(float(value) / 100.0, 4)
        notes.append(f"Interpreted {name} {value} as fraction {scaled}.")
        value = scaled
    return _parse_limit(value, name, default, 0.0, 1.0, notes, supplied)


def _parse_scalar(value, name, default, minimum, maximum, notes, supplied: bool):
    if not supplied:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        notes.append(f"Invalid {name}; using default {default}.")
        return default
    numeric = float(value)
    if not math.isfinite(numeric):
        notes.append(f"Invalid {name}; using default {default}.")
        return default
    if numeric < minimum or numeric > maximum:
        clamped = min(max(numeric, minimum), maximum)
        notes.append(f"{name} {value} is outside [{minimum}, {maximum}]; using {clamped}.")
        return clamped
    return numeric


def _parse_copies(value, notes: list[str], supplied: bool) -> int:
    if not supplied:
        return DEFAULT_COPIES
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        notes.append(f"Invalid copies_per_image; using default {DEFAULT_COPIES}.")
        return DEFAULT_COPIES
    if isinstance(value, float) and not value.is_integer():
        notes.append(f"Invalid copies_per_image; using default {DEFAULT_COPIES}.")
        return DEFAULT_COPIES
    copies = int(value)
    if copies < 0:
        notes.append(f"Invalid copies_per_image; using default {DEFAULT_COPIES}.")
        return DEFAULT_COPIES
    if copies > MAX_COPIES_PER_IMAGE:
        notes.append(
            f"copies_per_image {copies} exceeds {MAX_COPIES_PER_IMAGE}; "
            f"using {MAX_COPIES_PER_IMAGE}."
        )
        return MAX_COPIES_PER_IMAGE
    return copies


def _parse_seed(value, notes: list[str], supplied: bool) -> int:
    if not supplied:
        return DEFAULT_SEED
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        notes.append(f"Invalid seed; using default {DEFAULT_SEED}.")
        return DEFAULT_SEED
    if isinstance(value, float) and not value.is_integer():
        notes.append(f"Invalid seed; using default {DEFAULT_SEED}.")
        return DEFAULT_SEED
    seed = int(value)
    low, high = -2_147_483_648, 2_147_483_647
    if seed < low or seed > high:
        clamped = min(max(seed, low), high)
        notes.append(f"seed {value} is outside [{low}, {high}]; using {clamped}.")
        return clamped
    return seed


def _reset_output(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("originals", "augmented"):
        folder = destination / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def _iter_image_files(root: Path, scan_errors: list[str] | None = None):
    def _on_error(error: OSError) -> None:
        if scan_errors is not None:
            location = getattr(error, "filename", None) or root
            scan_errors.append(f"{location}: {error.strerror or error}")

    for directory, _dirnames, filenames in os.walk(root, onerror=_on_error):
        for filename in sorted(filenames):
            path = Path(directory) / filename
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield path


def _class_parts(root: Path, image_path: Path) -> tuple[str, Path]:
    relative = image_path.relative_to(root)
    if len(relative.parts) <= 1:
        return "unlabeled", Path("unlabeled") / relative.name
    return relative.parts[0], relative


def _load_rgb(image_path: Path) -> tuple[Image.Image, np.ndarray] | None:
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            if image.width < 1 or image.height < 1:
                return None
            rgb = _to_rgb(image)
            array = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
            if array.ndim == 2:
                array = np.stack([array, array, array], axis=-1)
            if array.ndim != 3 or array.shape[2] not in {1, 3}:
                return None
            if array.shape[2] == 1:
                array = np.repeat(array, 3, axis=2)
            return rgb, array
    except Exception:  # noqa: BLE001 - skip unreadable files and continue
        return None


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image.copy()
    has_alpha = image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _build_compose(transforms: list, seed: int) -> A.Compose:
    try:
        return A.Compose(transforms, seed=seed % (2**32))
    except TypeError:
        return A.Compose(transforms)


def _apply_single_technique(
    array: np.ndarray,
    technique: str,
    settings: dict,
    seed: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Apply exactly one augmentation technique deterministically."""
    random.seed(seed)
    np.random.seed(seed % (2**32))

    if technique == "rotate":
        limit = settings["rotation_limit"]
        angle = (limit, limit) if isinstance(limit, (int, float)) else limit
        transform = A.Rotate(
            limit=angle,
            border_mode=cv2.BORDER_CONSTANT,
            p=1.0,
        )
    elif technique == "hflip":
        transform = A.HorizontalFlip(p=1.0)
    elif technique == "vflip":
        transform = A.VerticalFlip(p=1.0)
    elif technique == "zoom":
        limit = float(settings["zoom_limit"])
        transform = A.Affine(
            scale=(1.0 + limit, 1.0 + limit),
            translate_percent=0.0,
            rotate=0.0,
            shear=0.0,
            interpolation=cv2.INTER_LINEAR,
            fit_output=False,
            keep_ratio=True,
            border_mode=cv2.BORDER_CONSTANT,
            p=1.0,
        )
    elif technique == "translate":
        shift = float(settings["translate_limit"])
        transform = A.Affine(
            scale=1.0,
            translate_percent={"x": (-shift, shift), "y": (-shift, shift)},
            rotate=0.0,
            shear=0.0,
            interpolation=cv2.INTER_LINEAR,
            fit_output=False,
            border_mode=cv2.BORDER_CONSTANT,
            p=1.0,
        )
    elif technique == "brightness":
        limit = settings["brightness_limit"]
        b_range = (limit, limit) if isinstance(limit, (int, float)) else limit
        transform = A.RandomBrightnessContrast(
            brightness_limit=b_range,
            contrast_limit=0.0,
            p=1.0,
        )
    elif technique == "contrast":
        limit = settings["contrast_limit"]
        c_range = (limit, limit) if isinstance(limit, (int, float)) else limit
        transform = A.RandomBrightnessContrast(
            brightness_limit=0.0,
            contrast_limit=c_range,
            p=1.0,
        )
    elif technique == "noise":
        std = float(settings["noise_std"])
        transform = A.GaussNoise(
            std_range=(std, std),
            p=1.0,
        )
    else:
        return np.ascontiguousarray(array)

    output = _build_compose([transform], seed)(image=array)["image"]
    output = np.ascontiguousarray(output)
    if output.dtype != np.uint8:
        output = np.clip(output, 0, 255).astype(np.uint8)
    if output.ndim == 2:
        output = np.stack([output, output, output], axis=-1)
    if output.shape[0] != height or output.shape[1] != width:
        resized = Image.fromarray(output[:, :, :3]).resize(
            (width, height),
            Image.Resampling.BILINEAR,
        )
        output = np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))
    if output.shape[0] < 1 or output.shape[1] < 1:
        raise ValueError("augmentation produced an empty image")
    return output


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def _save_array(array: np.ndarray, destination: Path) -> None:
    image = Image.fromarray(np.ascontiguousarray(array[:, :, :3]))
    suffix = destination.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(destination, format="JPEG", quality=95)
    elif suffix == ".png":
        image.save(destination, format="PNG")
    elif suffix == ".bmp":
        image.save(destination, format="BMP")
    elif suffix == ".webp":
        image.save(destination, format="WEBP", quality=95)
    else:
        image.save(destination.with_suffix(".jpg"), format="JPEG", quality=95)


def _data_url(image: Image.Image) -> str:
    preview = _to_rgb(image)
    preview.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _technique_descriptions(selected: list[str], settings: dict) -> list[str]:
    descriptions = []
    for name in selected:
        if name == "rotate":
            descriptions.append(f"rotate (rotation_limit={settings['rotation_limit']})")
        elif name == "zoom":
            descriptions.append(f"zoom (zoom_limit={settings['zoom_limit']})")
        elif name == "translate":
            descriptions.append(f"translate (translate_limit={settings['translate_limit']})")
        elif name == "brightness":
            descriptions.append(f"brightness (brightness_limit={settings['brightness_limit']})")
        elif name == "contrast":
            descriptions.append(f"contrast (contrast_limit={settings['contrast_limit']})")
        elif name == "noise":
            descriptions.append(f"noise (noise_std={settings['noise_std']})")
        else:
            descriptions.append(name)
    return descriptions


def _write_zip(destination: Path, changes: list[str]) -> str:
    zip_path = Path(str(destination) + ".zip")
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            file_count = 0
            for name in ("originals", "augmented"):
                root = destination / name
                if not root.exists():
                    continue
                for path in root.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(destination).as_posix())
                        file_count += 1
            if file_count == 0:
                for name in ("originals/", "augmented/"):
                    archive.writestr(zipfile.ZipInfo(name), "")
        changes.append(f"Created archive at {zip_path}")
        return f"/download/{_dataset_id(destination)}"
    except OSError as exc:
        changes.append(f"Failed to create ZIP archive: {exc}")
        return ""


def _failure(dataset_id: str, changes: list[str]) -> dict:
    return _result(
        dataset_id=dataset_id,
        before_total=0,
        before_dist={},
        after_total=0,
        after_dist={},
        changes=changes,
        preview=[],
        download_url="",
    )


def _count_phrase(count: int, singular: str, plural: str | None = None) -> str:
    label = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {label}"


def _distribution(counts: Counter | dict) -> dict[str, int]:
    return {label: int(counts[label]) for label in sorted(counts)}


def _result(
    dataset_id: str,
    before_total: int,
    before_dist: Counter | dict,
    after_total: int,
    after_dist: Counter | dict,
    changes: list[str],
    preview: list[dict],
    download_url: str,
) -> dict:
    return {
        "dataset_id": dataset_id,
        "before": {
            "total_items": int(before_total),
            "class_distribution": _distribution(before_dist),
        },
        "after": {
            "total_items": int(after_total),
            "class_distribution": _distribution(after_dist),
        },
        "changes": list(changes),
        "preview": preview,
        "download_url": download_url,
    }


if __name__ == "__main__":
    import json
    import tempfile
    from PIL import ImageDraw

    def _sample(kind: str, size: tuple[int, int], mode: str = "RGB") -> Image.Image:
        image = Image.new(mode, size, (255, 255, 255) if mode != "L" else 255)
        draw = ImageDraw.Draw(image)
        width, height = size
        if kind == "circle":
            fill = (20, 40, 200) if mode == "RGB" else 20
            draw.ellipse([2, 2, width - 3, height - 3], fill=fill)
        elif kind == "quad":
            draw.rectangle([0, 0, width // 2, height // 2], fill=(255, 0, 0))
            draw.rectangle([width // 2, 0, width - 1, height // 2], fill=(0, 255, 0))
            draw.rectangle([0, height // 2, width // 2, height - 1], fill=(0, 0, 255))
            draw.rectangle(
                [width // 2, height // 2, width - 1, height - 1],
                fill=(255, 255, 0),
            )
        else:
            draw.rectangle([0, 0, width - 1, height - 1], fill=(240, 240, 200))
            draw.text((2, 2), "A9", fill=(0, 0, 0))
        return image

    def _augmented_bytes(folder: Path) -> dict[str, bytes]:
        files = {}
        root = folder / "augmented"
        for path in sorted(root.rglob("*")):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
        return files

    temp_root = Path(tempfile.mkdtemp(prefix="image_augmenter_"))
    try:
        dataset = temp_root / "sample_images"
        (dataset / "cats").mkdir(parents=True)
        (dataset / "birds").mkdir(parents=True)
        _sample("circle", (64, 48), "RGB").save(dataset / "cats" / "circle.jpg", format="JPEG")
        _sample("quad", (36, 28), "RGB").save(dataset / "birds" / "quad.jpg", format="JPEG")
        _sample("text", (32, 32), "RGB").save(dataset / "note.jpg", format="JPEG")
        (dataset / "cats" / "broken.jpg").write_text("not a valid jpeg", encoding="utf-8")

        techniques = list(SUPPORTED_TECHNIQUES)
        params = {
            "rotation_limit": 90,
            "zoom_limit": 0.25,
            "translate_limit": 0.15,
            "brightness_limit": 0.3,
            "contrast_limit": 0.3,
            "noise_std": 0.08,
            "copies_per_image": 1,
            "seed": 42,
        }
        output_a = temp_root / "aug_a"
        output_b = temp_root / "aug_b"
        result = augment_images(str(dataset), str(output_a), techniques, params)
        json.dumps(result)
        augment_images(str(dataset), str(output_b), list(techniques), dict(params))

        print("Image augmenter summary")
        print(f"  dataset_id: {result['dataset_id']}")
        print(f"  before: {result['before']}")
        print(f"  after: {result['after']}")
        print("  changes:")
        for change in result["changes"]:
            print(f"    - {change}")
        print(f"  previews: {len(result['preview'])}")

        assert result["before"]["total_items"] == 3, f"expected 3 originals, got {result['before']}"
        assert result["after"]["total_items"] == 27, f"expected 3 + 24 = 27, got {result['after']}"
        assert _augmented_bytes(output_a) == _augmented_bytes(output_b), "same seed mismatch"
        print("All self-tests passed.")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)