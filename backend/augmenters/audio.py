"""Audio augmentation for the dataset augmentation API."""

import shutil
import zipfile
from pathlib import Path
from collections import Counter
from urllib.parse import quote

import librosa
import numpy as np
import soundfile as sf


SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
PREVIEW_LIMIT = 8

SUPPORTED_TECHNIQUES = {
    "noise_addition",
    "time_stretching",
    "pitch_shifting",
    "volume_adjustment",
    "time_shifting",
    "speed_adjustment",
    "normalization",
}


def augment_audio(
    input_folder: str,
    output_folder: str,
    techniques: list[str],
    params: dict,
) -> dict:

    dataset_id = Path(output_folder).name
    changes = []

    source = Path(input_folder)
    destination = Path(output_folder)

    if not source.exists() or not source.is_dir():
        return _failure(dataset_id, ["Input directory does not exist"])

    if source.resolve() == destination.resolve() or source.resolve() in destination.resolve().parents:
        return _failure(dataset_id, ["Output directory must be outside input directory"])

    if not isinstance(techniques, list):
        return _failure(dataset_id, ["Techniques must be a list"])

    if not isinstance(params, dict):
        params = {}

    selected = []
    for technique in techniques:
        if isinstance(technique, str) and technique in SUPPORTED_TECHNIQUES:
            if technique not in selected:
                selected.append(technique)
        else:
            changes.append(f"Unsupported technique skipped: {technique}")

    if destination.exists():
        shutil.rmtree(destination)

    destination.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        file for file in source.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    before_counts = Counter()
    after_counts = Counter()
    previews = []

    copied = 0
    generated = 0
    failed = 0

    for index, file_path in enumerate(audio_files):

        relative = file_path.relative_to(source)
        label = relative.parent.as_posix()

        if label == ".":
            label = "default"

        try:
            audio, sample_rate = sf.read(
                file_path,
                dtype="float32",
                always_2d=True
            )

            if audio.size == 0:
                failed += 1
                continue

            original_dest = destination / "originals" / relative
            original_dest.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(file_path, original_dest)

            before_counts[label] += 1
            after_counts[label] += 1
            copied += 1

            for technique in selected:

                augmented = audio.copy()

                try:

                    if technique == "noise_addition":
                        noise = np.random.normal(
                            0, 0.02, audio.shape
                        )
                        augmented = audio + noise

                    elif technique == "time_stretching":
                        augmented = librosa.effects.time_stretch(
                            audio.T, rate=0.8
                        ).T

                    elif technique == "pitch_shifting":
                        augmented = librosa.effects.pitch_shift(
                            audio.T,
                            sr=sample_rate,
                            n_steps=2
                        ).T

                    elif technique == "volume_adjustment":
                        factor = float(params.get("volume_factor", 1.5))
                        augmented = audio * factor

                    elif technique == "time_shifting":
                        shift_ms = float(params.get("shift_ms", 200))

                        if shift_ms < 0:
                            raise ValueError("Shift duration cannot be negative")

                        shift_samples = int(sample_rate * shift_ms / 1000)

                        augmented = np.zeros_like(audio)

                        if shift_samples == 0:
                           augmented = audio.copy()
                        elif shift_samples < audio.shape[0]:
                            augmented[shift_samples:] = audio[:-shift_samples]


                    elif technique == "speed_adjustment":
                        speed = float(params.get("speed_factor", 1.2))

                        if speed <= 0:
                            raise ValueError("Speed factor must be positive")

                        augmented = librosa.effects.time_stretch(audio.T, rate=speed
                            ).T
        

                    elif technique == "speed_adjustment":
                           speed = float(params.get("speed_factor", 1.2))
                           augmented = librosa.effects.time_stretch(
                            audio.T, rate=speed
                        ).T

                    elif technique == "normalization":
                        augmented = librosa.util.normalize(
                            audio, axis=0
                        )

                    if not np.all(np.isfinite(augmented)):
                        raise ValueError("Invalid audio values")

                    augmented = np.clip(augmented, -1.0, 1.0)

                    filename = (
                        f"{file_path.stem}_{technique}.wav"
                    )

                    augmented_dest = (
                        destination / "augmented" / relative.parent / filename
                    )

                    augmented_dest.parent.mkdir(
                        parents=True, exist_ok=True
                    )

                    sf.write(
                        augmented_dest,
                        augmented,
                        sample_rate
                    )

                    generated += 1
                    after_counts[label] += 1

                    if len(previews) < PREVIEW_LIMIT:
                        original_url = (
                            f"/media/{dataset_id}/"
                            f"originals/{quote(relative.as_posix(), safe='/')}"
                        )

                        augmented_relative = (
                            augmented_dest.relative_to(destination).as_posix()
                        )

                        augmented_url = (
                            f"/media/{dataset_id}/"
                            f"{quote(augmented_relative, safe='/')}"
                        )

                        previews.append({
                            "label": f"{label} ({technique})",
                            "original": original_url,
                            "augmented": augmented_url,
                        })

                except Exception as exc:
                    print(f"Audio augmentation error: {exc}")
                    failed += 1
        except Exception:
            failed += 1

    changes.append(f"Copied {copied} original audio files")

    if selected:
        changes.append(
        f"Applied techniques: {', '.join(selected)}"
    )

    changes.append(f"Generated {generated} augmented audio files")

    if failed:
        changes.append(f"Failed to process {failed} audio files or copies")

    if not audio_files:
        changes.append("No supported audio files found")

    download_url = _write_zip(destination, dataset_id, changes)

    return _result(
    dataset_id,
    sum(before_counts.values()),
    before_counts,
    sum(after_counts.values()),
    after_counts,
    changes,
    previews,
    download_url,
    )


def _write_zip(destination, dataset_id, changes):
    zip_path = Path(str(destination) + ".zip")

    try:
        with zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for folder in ("originals", "augmented"):
                root = destination / folder
                if root.exists():
                    for file in root.rglob("*"):
                        if file.is_file():
                            archive.write(
                                file,
                                file.relative_to(destination).as_posix()
                            )

        changes.append("Audio ZIP archive created successfully")
        return f"/download/{dataset_id}"

    except OSError as exc:
        changes.append(f"ZIP creation failed: {exc}")
        return ""


def _failure(dataset_id, changes):
    return _result(dataset_id, 0, {}, 0, {}, changes, [], "")


def _result(
    dataset_id,
    before_total,
    before_dist,
    after_total,
    after_dist,
    changes,
    preview,
    download_url,
):
    return {
        "dataset_id": dataset_id,
        "before": {
            "total_items": int(before_total),
            "class_distribution": dict(before_dist),
        },
        "after": {
            "total_items": int(after_total),
            "class_distribution": dict(after_dist),
        },
        "changes": changes,
        "preview": preview,
        "download_url": download_url,
    }