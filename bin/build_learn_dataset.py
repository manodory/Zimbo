#!/usr/bin/env python3
"""Build a combined Surya imagefolder dataset from reviewed *_learn subtitles."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from build_training_pairs_from_ass import load_crop, parse_ass
from extract_subs import OCR_REVIEW_MARKER, get_video_resolution, read_srt, run
from subtitle_editor_io import strip_rtl_unicode_controls


VIDEO_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".mpg", ".mpeg")


def image_text_hash(image_path: Path, text: str) -> str:
    digest = hashlib.sha256()
    with image_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def add_example(image_path: Path, image_name: str, text: str, images_dir: Path,
                metadata_file, seen: set[str]) -> bool:
    fingerprint = image_text_hash(image_path, text)
    if fingerprint in seen:
        return False
    seen.add(fingerprint)
    output_image = images_dir / image_name
    if image_path.resolve() != output_image.resolve():
        shutil.copyfile(image_path, output_image)
    metadata_file.write(json.dumps({
        "file_name": f"images/{image_name}",
        "text": text,
    }, ensure_ascii=False) + "\n")
    return True


def import_seed_datasets(seed_dirs, images_dir: Path, metadata_file, seen):
    imported = 0
    for seed_index, seed_dir in enumerate(seed_dirs, start=1):
        seed_path = Path(seed_dir).resolve()
        metadata_path = seed_path / "metadata.jsonl"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8-sig") as source:
            for row_index, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                relative_name = row.get("file_name")
                text = row.get("text")
                if not isinstance(relative_name, str) or not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Invalid dataset row {metadata_path}:{row_index}")
                image_path = (seed_path / relative_name).resolve()
                if os.path.commonpath((str(seed_path), str(image_path))) != str(seed_path):
                    raise ValueError(f"Dataset image escapes its folder: {image_path}")
                if not image_path.is_file():
                    raise FileNotFoundError(f"Dataset image not found: {image_path}")
                image_name = f"seed{seed_index:02d}_{row_index:05d}_{image_path.name}"
                if add_example(image_path, image_name, text, images_dir, metadata_file, seen):
                    imported += 1
    return imported


def resolve_video(subtitle_path: Path, videos_dir: Path) -> tuple[Path, str]:
    stem = re.sub(r"_learn$", "", subtitle_path.stem, flags=re.IGNORECASE)
    for extension in VIDEO_EXTENSIONS:
        video_path = videos_dir / f"{stem}{extension}"
        if video_path.is_file():
            return video_path, stem
    raise FileNotFoundError(
        f"No matching video found for {subtitle_path.name}; expected {stem} with a supported video extension under {videos_dir}"
    )


def subtitle_entries(path: Path):
    if path.suffix.lower() == ".ass":
        return parse_ass(str(path))
    if path.suffix.lower() == ".srt":
        return read_srt(str(path))
    raise ValueError(f"Unsupported learning subtitle format: {path}")


def build_dataset(subtitle_files, videos_dir: Path, crops_dir: Path,
                  output_dir: Path, seed_dirs):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty dataset folder: {output_dir}")
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    metadata_path = output_dir / "metadata.jsonl"
    total_seeded = 0
    total_added = 0
    report = []

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        total_seeded = import_seed_datasets(seed_dirs, images_dir, metadata_file, seen)
        for source_index, subtitle_file in enumerate(subtitle_files, start=1):
            subtitle_path = Path(subtitle_file).resolve()
            video_path, video_basename = resolve_video(subtitle_path, videos_dir)
            crop = load_crop(str(crops_dir), video_basename)
            if crop is None:
                report.append(f"[skip] {subtitle_path.name}: crop missing for {video_basename}")
                continue
            width, height = get_video_resolution(str(video_path))
            x, y, crop_width, crop_height = crop
            if x + crop_width > width or y + crop_height > height:
                report.append(f"[skip] {subtitle_path.name}: crop does not fit {width}x{height} video")
                continue

            entries = subtitle_entries(subtitle_path)
            source_stem = re.sub(
                r"[^A-Za-z0-9._-]+",
                "_",
                f"{subtitle_path.stem}_{subtitle_path.suffix[1:].lower()}",
            )
            path_digest = hashlib.sha256(
                str(subtitle_path).encode("utf-8")
            ).hexdigest()[:8]
            source_id = f"{source_stem}_{path_digest}"
            added = 0
            for entry_index, (start, end, text) in enumerate(entries, start=1):
                text = strip_rtl_unicode_controls(text)
                if text.startswith(OCR_REVIEW_MARKER):
                    report.append(f"[skip] {subtitle_path.name} cue {entry_index}: still marked for review")
                    continue
                image_name = f"{source_id}_{entry_index:05d}.png"
                image_path = images_dir / image_name
                try:
                    run([
                        "ffmpeg", "-y", "-ss", str(max((start + end) / 2.0, 0.0)),
                        "-i", str(video_path),
                        "-vf", f"crop={crop_width}:{crop_height}:{x}:{y}",
                        "-frames:v", "1", str(image_path),
                    ])
                except subprocess.CalledProcessError as exc:
                    report.append(f"[warn] {subtitle_path.name} cue {entry_index}: frame extraction failed ({exc})")
                    continue
                if not image_path.is_file():
                    report.append(f"[warn] {subtitle_path.name} cue {entry_index}: no frame extracted")
                    continue
                if add_example(image_path, image_name, text, images_dir, metadata_file, seen):
                    added += 1
                else:
                    image_path.unlink()
            total_added += added
            report.append(f"[ok] {subtitle_path.name}: {added}/{len(entries)} new pairs")

    if total_seeded + total_added == 0:
        raise ValueError("No training pairs were created; check subtitle/video matches and crop files.")
    return total_seeded, total_added, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtitle-files", nargs="+", required=True,
                        help="Reviewed *_learn.srt and/or *_learn.ass files.")
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument("--crops-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed-dataset", action="append", default=[],
                        help="Existing imagefolder dataset to carry into the new combined dataset; may be repeated.")
    args = parser.parse_args()
    try:
        seeded, added, report = build_dataset(
            args.subtitle_files,
            Path(args.videos_dir),
            Path(args.crops_dir),
            Path(args.output_dir),
            args.seed_dataset,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print("\n".join(report))
    print(f"\nDone: {seeded} existing pair(s) carried forward; {added} new pair(s) added.")


if __name__ == "__main__":
    main()
