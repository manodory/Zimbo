#!/usr/bin/env python3
"""Read, safely update, and synchronize SRT/ASS files for the GUI editor."""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


_SRT_TIME = re.compile(r"^(\d+:\d{2}:\d{2},\d{3})\s+-->\s+(\d+:\d{2}:\d{2},\d{3})(.*)$")
_ASS_TIME = re.compile(r"^\d+:\d{2}:\d{2}\.\d{2}$")


def _read_text(path):
    data = Path(path).read_bytes()
    has_bom = data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    return text, has_bom, newline


def _seconds(value, subtitle_format):
    if subtitle_format == "srt":
        match = re.fullmatch(r"(\d+):(\d{2}):(\d{2}),(\d{3})", value)
        if not match:
            raise ValueError(f"Invalid SRT timestamp: {value!r}")
        hours, minutes, seconds, millis = map(int, match.groups())
        return hours * 3600 + minutes * 60 + seconds + millis / 1000
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})\.(\d{2})", value)
    if not match:
        raise ValueError(f"Invalid ASS timestamp: {value!r}")
    hours, minutes, seconds, centiseconds = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds + centiseconds / 100


def _validate_entries(entries, subtitle_format):
    for index, entry in enumerate(entries, start=1):
        start = str(entry.get("start", ""))
        end = str(entry.get("end", ""))
        text = str(entry.get("text", ""))
        start_seconds = _seconds(start, subtitle_format)
        end_seconds = _seconds(end, subtitle_format)
        if end_seconds <= start_seconds:
            raise ValueError(f"Cue {index}: end time must be after start time.")
        if not text.strip():
            raise ValueError(f"Cue {index}: caption text cannot be empty.")


def _parse_srt(text):
    if not text.strip():
        return []
    entries = []
    blocks = re.split(r"\r?\n[ \t]*\r?\n", text.strip())
    for block_number, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ValueError(f"Invalid SRT block {block_number}.")
        match = _SRT_TIME.fullmatch(lines[1].strip())
        if not match:
            raise ValueError(f"Invalid timestamp range in SRT block {block_number}.")
        start, end, settings = match.groups()
        caption = "\n".join(lines[2:])
        if not caption.strip():
            raise ValueError(f"Missing caption text in SRT block {block_number}.")
        entries.append({
            "start": start,
            "end": end,
            "text": caption,
            "_settings": settings,
        })
    return entries


def _ass_event_format(lines):
    in_events = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            in_events = stripped.casefold() == "[events]"
        elif in_events and stripped.casefold().startswith("format:"):
            return [field.strip() for field in stripped.split(":", 1)[1].split(",")]
    return ["Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR",
            "MarginV", "Effect", "Text"]


def _ass_plain_text(raw_text):
    text = raw_text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
    return re.sub(r"\{[^}]*\}", "", text)


def _parse_ass(text):
    lines = text.splitlines()
    event_format = _ass_event_format(lines)
    indices = {name.casefold(): index for index, name in enumerate(event_format)}
    for required in ("start", "end", "text"):
        if required not in indices:
            raise ValueError(f"ASS Events Format is missing the {required!r} field.")

    entries = []
    line_indices = []
    for line_number, line in enumerate(lines):
        if not line.startswith("Dialogue:"):
            continue
        fields = line[len("Dialogue:"):].lstrip().split(",", len(event_format) - 1)
        if len(fields) != len(event_format):
            raise ValueError(f"Invalid ASS Dialogue line {line_number + 1}.")
        raw_text = fields[indices["text"]]
        caption = _ass_plain_text(raw_text)
        if not caption.strip():
            raise ValueError(f"Missing caption text on ASS Dialogue line {line_number + 1}.")
        entries.append({
            "start": fields[indices["start"]].strip(),
            "end": fields[indices["end"]].strip(),
            "text": caption,
            "_raw_text": raw_text,
        })
        line_indices.append(line_number)
    return entries, event_format, line_indices


def read_document(path):
    path = Path(path)
    subtitle_format = path.suffix.lower().lstrip(".")
    if subtitle_format not in {"srt", "ass"}:
        raise ValueError(f"Unsupported subtitle format: {path.suffix}")
    text, has_bom, newline = _read_text(path)
    if subtitle_format == "srt":
        entries = _parse_srt(text)
        metadata = {}
    else:
        entries, event_format, line_indices = _parse_ass(text)
        metadata = {
            "event_format": event_format,
            "line_indices": line_indices,
        }
    return {
        "path": str(path),
        "format": subtitle_format,
        "entries": entries,
        "has_bom": has_bom,
        "newline": newline,
        "_text": text,
        **metadata,
    }


def _atomic_write(path, text, has_bom):
    path = Path(path)
    prefix = b"\xef\xbb\xbf" if has_bom else b""
    payload = prefix + text.encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        os.replace(temp_name, path)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_srt(entries, newline):
    _validate_entries(entries, "srt")
    blocks = []
    for index, entry in enumerate(entries, start=1):
        settings = str(entry.get("_settings", ""))
        text = str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n")
        blocks.append(
            f"{index}{newline}{entry['start']} --> {entry['end']}{settings}"
            f"{newline}{text}"
        )
    return (newline * 2).join(blocks) + (newline * 2 if blocks else "")


def _default_ass_field(field, entry, style_name):
    name = field.casefold()
    values = {
        "layer": "0",
        "start": entry["start"],
        "end": entry["end"],
        "style": style_name,
        "name": "",
        "marginl": "0",
        "marginr": "0",
        "marginv": "0",
        "effect": "",
        "text": str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N"),
    }
    return values.get(name, "")


def _format_ass(document, entries):
    _validate_entries(entries, "ass")
    lines = document["_text"].splitlines()
    event_format = _ass_event_format(lines)
    indices = {name.casefold(): index for index, name in enumerate(event_format)}
    line_indices = document["line_indices"]
    style_match = re.search(r"(?im)^Style:\s*([^,\r\n]+)", document["_text"])
    style_name = style_match.group(1).strip() if style_match else "Default"
    dialogue_index = 0
    for line_index in line_indices:
        if dialogue_index >= len(entries):
            break
        line = lines[line_index]
        fields = line[len("Dialogue:"):].lstrip().split(",", len(event_format) - 1)
        entry = entries[dialogue_index]
        original_entry = document["entries"][dialogue_index]
        raw_text = fields[indices["text"]]
        if str(entry["text"]) != original_entry["text"]:
            if re.search(r"\{[^}]*\}", raw_text):
                raise ValueError(
                    f"Cue {dialogue_index + 1} has ASS inline formatting. "
                    "Edit its text in Subtitle Edit to preserve that formatting."
                )
            raw_text = str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
        fields[indices["start"]] = str(entry["start"])
        fields[indices["end"]] = str(entry["end"])
        fields[indices["text"]] = raw_text
        lines[line_index] = "Dialogue: " + ",".join(fields)
        dialogue_index += 1

    if len(entries) > dialogue_index:
        new_lines = []
        for entry in entries[dialogue_index:]:
            fields = [_default_ass_field(field, entry, style_name) for field in event_format]
            new_lines.append("Dialogue: " + ",".join(fields))
        lines.extend(new_lines)

    newline = document["newline"]
    return newline.join(lines) + (newline if document["_text"].endswith(("\n", "\r")) else "")


def write_document(path, entries, expected_sha256=None):
    document = read_document(path)
    if expected_sha256 and _sha256(path) != expected_sha256:
        raise ValueError("Subtitle changed on disk since it was loaded; reload before saving.")
    if document["format"] == "srt":
        entries_with_settings = []
        for index, entry in enumerate(entries):
            entry = dict(entry)
            if "_settings" not in entry and index < len(document["entries"]):
                entry["_settings"] = document["entries"][index].get("_settings", "")
            entries_with_settings.append(entry)
        text = _format_srt(entries_with_settings, document["newline"])
    else:
        text = _format_ass(document, entries)
    _atomic_write(path, text, document["has_bom"])
    return read_document(path)


def _public_entries(entries):
    return [
        {"start": entry["start"], "end": entry["end"], "text": entry["text"]}
        for entry in entries
    ]


def _public_document(document):
    return {
        "path": document["path"],
        "format": document["format"],
        "entries": _public_entries(document["entries"]),
    }


def _is_represented(generated_entry, fixed_entries):
    start = _seconds(generated_entry["start"], "ass" if "." in generated_entry["start"] else "srt")
    for fixed_entry in fixed_entries:
        fixed_format = "ass" if "." in fixed_entry["start"] else "srt"
        fixed_start = _seconds(fixed_entry["start"], fixed_format)
        fixed_end = _seconds(fixed_entry["end"], fixed_format)
        if abs(start - fixed_start) <= 0.05:
            return True
        if fixed_start - 0.75 <= start <= fixed_end + 0.75:
            return True
    return False


def sync_fixed(generated_path, fixed_path):
    generated = read_document(generated_path)
    fixed_path = Path(fixed_path)
    if generated["format"] != fixed_path.suffix.lower().lstrip("."):
        raise ValueError("Generated and _fixed subtitle formats must match.")
    if not fixed_path.exists():
        try:
            with open(fixed_path, "xb") as fixed_stream:
                with open(generated_path, "rb") as generated_stream:
                    shutil.copyfileobj(generated_stream, fixed_stream)
            shutil.copystat(generated_path, fixed_path)
        except FileExistsError:
            pass
        else:
            return {
                "created": True,
                "added": len(generated["entries"]),
                "entries": _public_entries(read_document(fixed_path)["entries"]),
            }

    fixed_hash = _sha256(fixed_path)
    fixed = read_document(fixed_path)
    if _sha256(fixed_path) != fixed_hash:
        raise ValueError("_fixed subtitle changed while it was being synchronized; retry.")
    if fixed["format"] != generated["format"]:
        raise ValueError("Existing _fixed subtitle format does not match the generated file.")
    additions = [
        entry for entry in generated["entries"]
        if not _is_represented(entry, fixed["entries"])
    ]
    if additions:
        combined = list(fixed["entries"]) + additions
        write_document(fixed_path, combined, expected_sha256=fixed_hash)
    return {
        "created": False,
        "added": len(additions),
        "entries": _public_entries(read_document(fixed_path)["entries"]),
    }


def _entries_for_write(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError("Entry payload must be a JSON array.")
    return payload


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    read_parser = subparsers.add_parser("read")
    read_parser.add_argument("path")
    sync_parser = subparsers.add_parser("sync")
    sync_parser.add_argument("generated")
    sync_parser.add_argument("fixed")
    write_parser = subparsers.add_parser("write")
    write_parser.add_argument("path")
    write_parser.add_argument("entries_json")
    write_parser.add_argument("--expected-sha256", default=None)
    args = parser.parse_args()

    if args.command == "read":
        result = _public_document(read_document(args.path))
    elif args.command == "sync":
        result = sync_fixed(args.generated, args.fixed)
    else:
        result = _public_document(write_document(
            args.path,
            _entries_for_write(args.entries_json),
            expected_sha256=args.expected_sha256,
        ))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
