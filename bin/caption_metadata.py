"""Persist representative OCR crop images and their generated subtitle cues."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from subtitle_editor_io import read_document, timestamp_to_seconds


def _project_relative_path(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path must be inside the project folder: {path}") from exc


def _mapping_path(project_root: Path, subtitle_path: Path) -> Path:
    relative_subtitle = _project_relative_path(project_root, subtitle_path)
    digest = hashlib.sha256(relative_subtitle.encode("utf-8")).hexdigest()[:20]
    return project_root / "metadata" / "subtitle_crops" / digest / "mapping.json"


def _deleted_cues_path(project_root: Path, subtitle_path: Path) -> Path:
    relative_subtitle = _project_relative_path(project_root, subtitle_path)
    digest = hashlib.sha256(relative_subtitle.encode("utf-8")).hexdigest()[:20]
    return project_root / "metadata" / "fixed_deletions" / f"{digest}.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(values, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp_name, path)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def load_my_subtitle_format(subtitle_path: Path | str) -> str | None:
    subtitle_path = Path(subtitle_path)
    path = subtitle_path.with_name(f"{subtitle_path.name}.my-format.json")
    if not path.is_file():
        return None
    values = json.loads(path.read_text(encoding="utf-8"))
    if values != {"format_version": 1, "format": "ass"}:
        raise ValueError(f"Invalid My Subtitle format metadata: {path}")
    return "ass"


def save_my_subtitle_format(subtitle_path: Path | str) -> None:
    subtitle_path = Path(subtitle_path)
    path = subtitle_path.with_name(f"{subtitle_path.name}.my-format.json")
    _write_json(path, {"format_version": 1, "format": "ass"})


def load_deleted_cues(
    project_root: Path | str,
    subtitle_path: Path | str,
) -> dict[int, dict]:
    project_root = Path(project_root).expanduser().resolve()
    subtitle_path = Path(subtitle_path).expanduser().resolve()
    relative_subtitle = _project_relative_path(project_root, subtitle_path)
    path = _deleted_cues_path(project_root, subtitle_path)
    if not path.is_file():
        return {}
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or values.get("format_version") != 1:
        raise ValueError(f"Unsupported deleted-cue metadata: {path}")
    if values.get("subtitle") != relative_subtitle:
        raise ValueError(f"Deleted-cue metadata does not match {subtitle_path}")
    if values.get("subtitle_sha256") != _sha256(subtitle_path):
        prefix = values.get("generated_prefix")
        if not isinstance(prefix, list):
            return {}
        entries = read_document(subtitle_path)["entries"]
        current = [(entry["start"], entry["end"]) for entry in entries[:len(prefix)]]
        saved = [
            (entry.get("start"), entry.get("end")) if isinstance(entry, dict) else None
            for entry in prefix
        ]
        if current != saved:
            return {}
    cues = values.get("deleted_cues")
    if not isinstance(cues, list):
        raise ValueError(f"Invalid deleted-cue list: {path}")
    result = {}
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        index = cue.get("index")
        if isinstance(index, int) and index > 0:
            result[index] = {
                "start": str(cue.get("start", "")),
                "end": str(cue.get("end", "")),
                "fixed_start": str(cue.get("fixed_start", "")),
                "fixed_end": str(cue.get("fixed_end", "")),
            }
    return result


def save_deleted_cues(
    project_root: Path | str,
    subtitle_path: Path | str,
    cues: dict[int, dict],
) -> Path | None:
    project_root = Path(project_root).expanduser().resolve()
    subtitle_path = Path(subtitle_path).expanduser().resolve()
    relative_subtitle = _project_relative_path(project_root, subtitle_path)
    path = _deleted_cues_path(project_root, subtitle_path)
    if not cues:
        if path.is_file():
            path.unlink()
        return None
    values = {
        "format_version": 1,
        "subtitle": relative_subtitle,
        "subtitle_sha256": _sha256(subtitle_path),
        "generated_prefix": [
            {"start": entry["start"], "end": entry["end"], "text": entry["text"]}
            for entry in read_document(subtitle_path)["entries"]
        ],
        "deleted_cues": [
            {"index": index, **cues[index]}
            for index in sorted(cues)
        ],
    }
    _write_json(path, values)
    return path


def write_caption_crop_mapping(
    metadata_dir: Path | str,
    subtitle_path: Path | str,
    video_path: Path | str,
    entries: list[tuple],
) -> Path:
    metadata_dir = Path(metadata_dir).expanduser().resolve()
    project_root = metadata_dir.parent
    if metadata_dir.name.casefold() != "metadata":
        raise ValueError(f"Metadata folder must be named 'metadata': {metadata_dir}")
    subtitle_path = Path(subtitle_path).expanduser().resolve()
    video_path = Path(video_path).expanduser().resolve()
    subtitle_relative = _project_relative_path(project_root, subtitle_path)
    video_relative = _project_relative_path(project_root, video_path)
    mapping_path = _mapping_path(project_root, subtitle_path)
    images_dir = mapping_path.parent / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cues_by_index = {}
    if mapping_path.is_file():
        existing = json.loads(mapping_path.read_text(encoding="utf-8"))
        if (
            isinstance(existing, dict)
            and existing.get("subtitle") == subtitle_relative
            and isinstance(existing.get("cues"), list)
        ):
            same_subtitle = existing.get("subtitle_sha256") == _sha256(
                subtitle_path
            )
            current_entries = (
                None
                if same_subtitle
                else read_document(subtitle_path)["entries"]
            )
            for cue in existing["cues"]:
                if not isinstance(cue, dict) or not isinstance(cue.get("index"), int):
                    continue
                index = cue["index"]
                if index < 1:
                    continue
                image_value = cue.get("image")
                if not isinstance(image_value, str):
                    continue
                if current_entries is not None:
                    if index > len(current_entries):
                        continue
                    current_entry = current_entries[index - 1]
                    try:
                        timing_matches = (
                            abs(
                                timestamp_to_seconds(current_entry["start"])
                                - float(cue["start"])
                            )
                            < 0.001
                            and abs(
                                timestamp_to_seconds(current_entry["end"])
                                - float(cue["end"])
                            )
                            < 0.001
                        )
                    except (KeyError, TypeError, ValueError):
                        timing_matches = False
                    if not timing_matches:
                        continue
                image_path = (project_root / image_value).resolve()
                try:
                    image_path.relative_to(project_root)
                except ValueError:
                    continue
                if image_path.is_file():
                    cues_by_index[cue["index"]] = cue

    for default_index, entry in enumerate(entries, start=1):
        frame_value = entry[3] if len(entry) > 3 else None
        if not frame_value:
            continue
        index = entry[4] if len(entry) > 4 else default_index
        if not isinstance(index, int) or index < 1:
            raise ValueError(f"Invalid subtitle cue index: {index!r}")
        frame_path = Path(frame_value).expanduser().resolve()
        if not frame_path.is_file():
            raise FileNotFoundError(f"OCR crop frame is missing: {frame_path}")
        image_path = images_dir / f"cue_{index:05d}.png"
        shutil.copyfile(frame_path, image_path)
        cues_by_index[index] = {
            "index": index,
            "start": float(entry[0]),
            "end": float(entry[1]),
            "image": image_path.relative_to(project_root).as_posix(),
        }

    mapping = {
        "format_version": 1,
        "subtitle": subtitle_relative,
        "subtitle_sha256": _sha256(subtitle_path),
        "video": video_relative,
        "cues": [
            cues_by_index[index]
            for index in sorted(cues_by_index)
        ],
    }
    _write_json(mapping_path, mapping)
    return mapping_path


def load_caption_crop(
    project_root: Path | str,
    subtitle_path: Path | str,
    cue_index: int,
) -> Path | None:
    project_root = Path(project_root).expanduser().resolve()
    subtitle_path = Path(subtitle_path).expanduser().resolve()
    subtitle_relative = _project_relative_path(project_root, subtitle_path)
    mapping_path = _mapping_path(project_root, subtitle_path)
    if not mapping_path.is_file():
        return None

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or mapping.get("format_version") != 1:
        raise ValueError(f"Unsupported caption-crop metadata: {mapping_path}")
    if mapping.get("subtitle") != subtitle_relative:
        raise ValueError(f"Caption-crop metadata does not match {subtitle_path}")
    if mapping.get("subtitle_sha256") != _sha256(subtitle_path):
        return None
    cues = mapping.get("cues")
    if not isinstance(cues, list):
        raise ValueError(f"Invalid cue list in caption-crop metadata: {mapping_path}")
    cue = next(
        (
            item for item in cues
            if isinstance(item, dict) and item.get("index") == cue_index
        ),
        None,
    )
    if cue is None:
        return None
    image_value = cue.get("image")
    if not isinstance(image_value, str):
        raise ValueError(f"Invalid image path in caption-crop metadata: {mapping_path}")
    image_path = (project_root / image_value).resolve()
    try:
        image_path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Caption-crop image escapes the project folder: {image_path}") from exc
    return image_path if image_path.is_file() else None
