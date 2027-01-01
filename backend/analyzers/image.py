import base64
import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

import imagehash
from PIL import Image, ImageDraw

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _get_label(img_path: Path, root_path: Path) -> str:
    rel_parts = img_path.relative_to(root_path).parts
    return rel_parts[0] if len(rel_parts) > 1 else "unlabeled"


def _to_base64_thumbnail(img: Image.Image, size=(200, 200)) -> str:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail(size)
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=80)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_images(folder_path: str, dataset_id: str = "local-test") -> dict:
    root = Path(folder_path)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    image_files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    corrupted_files: List[str] = []
    widths: List[int] = []
    heights: List[int] = []
    modes: Counter = Counter()
    class_distribution: Counter = Counter()
    hashes: List[tuple] = []
    duplicate_pairs: List[tuple] = []
    duplicate_files: set = set()
    previews: List[Dict[str, str]] = []
    unique_dimensions = set()

    for img_path in sorted(image_files):
        label = _get_label(img_path, root)
        rel_name = str(img_path.relative_to(root))

        try:
            with Image.open(img_path) as img:
                img.load()
                w, h = img.size
                widths.append(w)
                heights.append(h)
                unique_dimensions.add((w, h))
                modes[img.mode] += 1
                class_distribution[label] += 1

                phash = imagehash.phash(img.convert("RGB"))
                for prev_name, prev_hash in hashes:
                    if phash - prev_hash <= 4:
                        duplicate_pairs.append((prev_name, rel_name))
                        duplicate_files.add(rel_name)
                        break
                hashes.append((rel_name, phash))

                if len(previews) < 4:
                    previews.append({
                        "label": label,
                        "filename": img_path.name,
                        "src": _to_base64_thumbnail(img),
                    })
        except Exception:
            corrupted_files.append(rel_name)

    total_items = len(image_files)
    valid_count = len(widths)
    issues: List[str] = []
    quality_score = 100

    if corrupted_files:
        issues.append(f"{len(corrupted_files)} corrupted/unreadable image(s) found")
        quality_score -= min(30, len(corrupted_files) * 10)

    if duplicate_files:
        issues.append(f"{len(duplicate_files)} exact or near-duplicate image(s) detected")
        quality_score -= min(25, len(duplicate_files) * 5)

    if len(unique_dimensions) > 1:
        issues.append(f"Inconsistent image dimensions ({len(unique_dimensions)} unique sizes)")
        quality_score -= 10

    if len(class_distribution) > 1:
        counts = list(class_distribution.values())
        if max(counts) / max(1, min(counts)) >= 1.5:
            issues.append("Class imbalance detected across subfolders")
            quality_score -= 15

    if total_items == 0:
        issues.append("No supported image files found")
        quality_score = 0

    quality_score = max(0, min(100, quality_score))

    metrics = {
        "valid_images": valid_count,
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:10],
        "duplicate_count": len(duplicate_files),
        "duplicate_pairs": duplicate_pairs[:10],
        "dimensions": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "avg_width": round(sum(widths) / valid_count, 1) if valid_count else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "avg_height": round(sum(heights) / valid_count, 1) if valid_count else 0,
            "unique_sizes": len(unique_dimensions),
        },
        "color_modes": dict(modes),
    }

    return {
        "dataset_id": dataset_id,
        "modality": "image",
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
        (tmp_path / "cats").mkdir()
        (tmp_path / "dogs").mkdir()

        base_img = Image.new("RGB", (128, 128), color=(220, 120, 80))
        ImageDraw.Draw(base_img).rectangle([20, 20, 90, 90], fill=(255, 255, 255))
        base_img.save(tmp_path / "cats" / "cat1.jpg")
        base_img.save(tmp_path / "cats" / "cat1_dup.jpg")

        cat2 = Image.new("RGB", (160, 120), color=(80, 140, 220))
        cat2.save(tmp_path / "cats" / "cat2.png")

        dog1 = Image.new("RGB", (128, 128), color=(60, 180, 90))
        dog1.save(tmp_path / "dogs" / "dog1.jpg")

        (tmp_path / "dogs" / "bad.jpg").write_text("not an image")

        result = analyze_images(str(tmp_path))
        printable = {k: (f"[{len(v)} base64 previews]" if k == "preview" else v) for k, v in result.items()}
        print(json.dumps(printable, indent=2))