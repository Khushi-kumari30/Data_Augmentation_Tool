import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

import soundfile as sf

VALID_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}


def _get_label(audio_path: Path, root_path: Path) -> str:
    rel_parts = audio_path.relative_to(root_path).parts
    return rel_parts[0] if len(rel_parts) > 1 else "unlabeled"


def _get_file_hash(audio_path: Path) -> str:
    hasher = hashlib.sha256()

    with open(audio_path, "rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(4096), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def analyze_audio(folder_path: str, dataset_id: str = "local-test") -> dict:
    root = Path(folder_path)

    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    audio_files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    corrupted_files: List[str] = []
    durations: List[float] = []
    sample_rates: Counter = Counter()
    channels: Counter = Counter()
    formats: Counter = Counter()
    class_distribution: Counter = Counter()
    file_sizes: List[float] = []
    hashes: Dict[str, str] = {}
    duplicate_files: set = set()
    previews: List[Dict] = []

    for audio_path in sorted(audio_files):
        label = _get_label(audio_path, root)
        rel_name = str(audio_path.relative_to(root))

        try:
            info = sf.info(str(audio_path))

            if info.frames <= 0 or info.samplerate <= 0:
                raise ValueError("Invalid audio file")

            duration = info.duration
            sample_rate = info.samplerate
            channel_count = info.channels
            file_size = audio_path.stat().st_size

            durations.append(duration)
            sample_rates[sample_rate] += 1
            channels[channel_count] += 1
            formats[audio_path.suffix.lower()] += 1
            file_sizes.append(file_size / (1024 * 1024))
            class_distribution[label] += 1

            file_hash = _get_file_hash(audio_path)

            if file_hash in hashes:
                duplicate_files.add(rel_name)
            else:
                hashes[file_hash] = rel_name

            if len(previews) < 4:
                previews.append({
                    "label": label,
                    "filename": audio_path.name,
                    "duration": round(duration, 2),
                    "sample_rate": sample_rate,
                    "channels": channel_count,
                    "format": audio_path.suffix.lower(),
                })

        except Exception:
            corrupted_files.append(rel_name)

    total_items = len(audio_files)
    valid_count = len(durations)

    issues: List[str] = []
    quality_score = 100

    if corrupted_files:
        issues.append(
            f"{len(corrupted_files)} corrupted/unreadable audio file(s) found"
        )
        quality_score -= min(30, len(corrupted_files) * 10)

    if duplicate_files:
        issues.append(
            f"{len(duplicate_files)} duplicate audio file(s) detected"
        )
        quality_score -= min(25, len(duplicate_files) * 5)

    if len(sample_rates) > 1:
        issues.append(
            f"Inconsistent sample rates ({len(sample_rates)} different rates)"
        )
        quality_score -= 10

    if len(channels) > 1:
        issues.append(
            "Inconsistent number of audio channels"
        )
        quality_score -= 10

    if valid_count > 1:
        if max(durations) / max(0.01, min(durations)) >= 5:
            issues.append("Large variation in audio durations")
            quality_score -= 5

    if len(class_distribution) > 1:
        counts = list(class_distribution.values())

        if max(counts) / max(1, min(counts)) >= 1.5:
            issues.append("Class imbalance detected across subfolders")
            quality_score -= 15

    if total_items == 0:
        issues.append("No supported audio files found")
        quality_score = 0

    quality_score = max(0, min(100, quality_score))

    metrics = {
        "valid_audio": valid_count,
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:10],
        "duplicate_count": len(duplicate_files),
        "duplicate_files": list(duplicate_files)[:10],

        "duration": {
            "min_duration": round(min(durations), 2) if durations else 0,
            "max_duration": round(max(durations), 2) if durations else 0,
            "avg_duration": round(sum(durations) / valid_count, 2)
            if valid_count else 0,
        },

        "sample_rates": dict(sample_rates),
        "channels": dict(channels),
        "formats": dict(formats),

        "file_size_mb": {
            "min_size": round(min(file_sizes), 2) if file_sizes else 0,
            "max_size": round(max(file_sizes), 2) if file_sizes else 0,
            "avg_size": round(sum(file_sizes) / valid_count, 2)
            if valid_count else 0,
        },
    }

    return {
        "dataset_id": dataset_id,
        "modality": "audio",
        "quality_score": quality_score,

        "summary": {
            "total_items": total_items,
            "issues_found": len(issues),
        },

        "issues": issues,
        "metrics": metrics,
        "class_distribution": dict(class_distribution),
        "preview": previews,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        (tmp_path / "speech").mkdir()
        (tmp_path / "music").mkdir()

        result = analyze_audio(str(tmp_path))

        print(json.dumps(result, indent=2))