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
_IGNORE_HASH = object()
_RTL_EMBEDDING = "\u202b"


OCR_REVIEW_MARKER = "[OCR UNCERTAIN - please review/retype this line]"

ASS_HEADER = (
    "[Script Info]\n"
    "Title: OCR subtitles\n"
    "ScriptType: v4.00+\n"
    "WrapStyle: 2\n"
    "ScaledBorderAndShadow: yes\n"
    "YCbCr Matrix: TV.709\n\n"
    "[V4+ Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
    "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
    "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
    "Alignment, MarginL, MarginR, MarginV, Encoding\n"
    "Style: Default,Arial,24,&H00FFFFFF,&H000000FF,&H00000000,"
    "&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,30,1\n\n"
    "[Events]\n"
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
    "MarginV, Effect, Text\n"
)


def strip_rtl_unicode_controls(text):
    return text.translate(str.maketrans("", "", "\u200f\u202b\u202c"))


def fix_rtl_unicode_controls(text):
    parts = re.split(r"(\r\n|\r|\n)", text)
    for index in range(0, len(parts), 2):
        parts[index] = _RTL_EMBEDDING + parts[index].replace(_RTL_EMBEDDING, "")
    return "".join(parts)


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


def timestamp_to_seconds(value):
    return _seconds(value, "srt" if "," in value else "ass")


def timestamp_to_ass(value):
    centiseconds = round(timestamp_to_seconds(value) * 100)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{fraction:02d}"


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


def validate_document(document):
    _validate_entries(document["entries"], document["format"])


def srt_to_ass_document(document):
    if document["format"] != "srt":
        raise ValueError("Only SRT subtitles can be converted to ASS.")
    _validate_entries(document["entries"], "srt")
    entries = []
    for entry in document["entries"]:
        converted = {
            "start": timestamp_to_ass(entry["start"]),
            "end": timestamp_to_ass(entry["end"]),
            "text": entry["text"],
        }
        entries.append(converted)
    _validate_entries(entries, "ass")
    lines = []
    for entry in entries:
        text = str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
        if _ass_plain_text(text) != entry["text"]:
            raise ValueError("An SRT caption contains text that cannot be preserved in ASS.")
        lines.append(
            f"Dialogue: 0,{entry['start']},{entry['end']},Default,,0,0,0,,{text}\n"
        )
    text = ASS_HEADER + "".join(lines)
    parsed, event_format, line_indices = _parse_ass(text)
    return {
        "path": document["path"], "format": "ass", "entries": parsed,
        "has_bom": document["has_bom"], "newline": document["newline"], "_text": text,
        "event_format": event_format, "line_indices": line_indices,
    }


def _ass_styles(document):
    if document["format"] != "ass":
        raise ValueError("Subtitle styling is available only for ASS files.")
    lines = document["_text"].splitlines(keepends=True)
    in_styles = False
    fields = None
    styles = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_styles = stripped.casefold() == "[v4+ styles]"
        elif in_styles and stripped.casefold().startswith("format:"):
            if fields is not None:
                raise ValueError("ASS file contains multiple style formats.")
            fields = [name.strip().casefold() for name in stripped.split(":", 1)[1].split(",")]
            if len(fields) != len(set(fields)):
                raise ValueError("ASS style format contains duplicate fields.")
        elif in_styles and stripped.casefold().startswith("style:"):
            if fields is None:
                raise ValueError("ASS styles have no Format line.")
            match = re.match(r"^(\s*Style:\s*)(.*?)(\r\n|\n|\r)?$", line, re.IGNORECASE)
            if not match:
                raise ValueError("Invalid ASS style line.")
            values = match.group(2).split(",")
            if len(values) != len(fields):
                raise ValueError("ASS style field count does not match its Format line.")
            styles.append((index, match.group(1), values, match.group(3) or ""))
    required = {
        "fontname", "fontsize", "primarycolour", "outlinecolour", "bold", "italic",
        "alignment", "marginl", "marginr", "marginv",
    }
    if not fields or not styles or not required.issubset(fields):
        raise ValueError("ASS file does not have a supported V4+ style definition.")
    return lines, fields, styles


def _ass_color(value):
    match = re.fullmatch(r"&H([0-9a-fA-F]{6}|[0-9a-fA-F]{8})&?", value.strip())
    if not match:
        raise ValueError(f"Invalid ASS style color: {value!r}")
    digits = match.group(1).zfill(8)
    return f"#{digits[6:8]}{digits[4:6]}{digits[2:4]}".upper()


def read_ass_style(document):
    _lines, fields, styles = _ass_styles(document)
    values = dict(zip(fields, (value.strip() for value in styles[0][2])))
    try:
        result = {
            "fontname": values["fontname"],
            "fontsize": float(values["fontsize"]),
            "primarycolour": _ass_color(values["primarycolour"]),
            "outlinecolour": _ass_color(values["outlinecolour"]),
            "bold": int(values["bold"]) != 0,
            "italic": int(values["italic"]) != 0,
            "alignment": int(values["alignment"]),
            "marginl": int(values["marginl"]),
            "marginr": int(values["marginr"]),
            "marginv": int(values["marginv"]),
        }
    except (ValueError, KeyError) as exc:
        raise ValueError("ASS style contains an invalid value.") from exc
    if (not result["fontname"] or not 1 <= result["fontsize"] <= 1000
            or not 1 <= result["alignment"] <= 9
            or any(not 0 <= result[key] <= 9999 for key in ("marginl", "marginr", "marginv"))):
        raise ValueError("ASS style contains a value outside the supported range.")
    return result


def update_ass_style(document, style):
    lines, fields, styles = _ass_styles(document)
    font = str(style["fontname"]).strip()
    if not font or any(char in font for char in ",\r\n"):
        raise ValueError("Font name cannot be empty or contain commas or line breaks.")
    try:
        size = float(style["fontsize"])
        alignment = int(style["alignment"])
        margins = {key: int(style[key]) for key in ("marginl", "marginr", "marginv")}
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Invalid ASS style settings.") from exc
    if not 1 <= size <= 1000 or not 1 <= alignment <= 9 or any(not 0 <= value <= 9999 for value in margins.values()):
        raise ValueError("ASS style settings are outside the supported range.")
    colors = {}
    for key in ("primarycolour", "outlinecolour"):
        value = str(style[key])
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError("Colors must be specified as #RRGGBB.")
        colors[key] = value[5:7] + value[3:5] + value[1:3]
    for index, prefix, values, newline in styles:
        for field, value in {
            "fontname": font, "fontsize": f"{size:g}", "bold": "-1" if style["bold"] else "0",
            "italic": "-1" if style["italic"] else "0", "alignment": str(alignment),
            **{key: str(value) for key, value in margins.items()},
        }.items():
            values[fields.index(field)] = value
        for field, bgr in colors.items():
            position = fields.index(field)
            existing = values[position].strip()
            _ass_color(existing)
            digits = existing[2:].rstrip("&").zfill(8)
            values[position] = f"&H{digits[:2]}{bgr.upper()}"
        lines[index] = prefix + ",".join(values) + newline
    return dict(document, _text="".join(lines))


def _atomic_write(path, text, has_bom, expected_sha256=_IGNORE_HASH):
    path = Path(path)
    prefix = b"\xef\xbb\xbf" if has_bom else b""
    payload = prefix + text.encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        if expected_sha256 is not _IGNORE_HASH:
            current_hash = _sha256(path) if path.is_file() else None
            if current_hash != expected_sha256:
                raise ValueError("Subtitle changed on disk while saving; reload before saving.")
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


class SubtitleInlineFormattingError(ValueError):
    pass


def _format_ass(document, entries, deleted_indices=None):
    _validate_entries(entries, "ass")
    lines = document["_text"].splitlines()
    event_format = _ass_event_format(lines)
    indices = {name.casefold(): index for index, name in enumerate(event_format)}
    line_indices = document["line_indices"]
    deleted_indices = set(deleted_indices or ())
    if any(index < 0 or index >= len(line_indices) for index in deleted_indices):
        raise ValueError("Deleted ASS cue index is outside the source subtitle.")
    style_match = re.search(r"(?im)^Style:\s*([^,\r\n]+)", document["_text"])
    style_name = style_match.group(1).strip() if style_match else "Default"
    retained_source_indices = [
        index for index in range(len(line_indices)) if index not in deleted_indices
    ]
    for dialogue_index, source_index in enumerate(retained_source_indices):
        if dialogue_index >= len(entries):
            break
        line_index = line_indices[source_index]
        line = lines[line_index]
        fields = line[len("Dialogue:"):].lstrip().split(",", len(event_format) - 1)
        entry = entries[dialogue_index]
        original_entry = document["entries"][source_index]
        raw_text = fields[indices["text"]]
        if str(entry["text"]) != original_entry["text"]:
            if re.search(r"\{[^}]*\}", raw_text):
                if str(entry["text"]) != fix_rtl_unicode_controls(original_entry["text"]):
                    raise SubtitleInlineFormattingError(
                        f"Cue {dialogue_index + 1} has ASS inline formatting. "
                        "Edit its text in Subtitle Edit to preserve that formatting."
                    )
                parts = re.split(r"(\\[Nn])", raw_text)
                for index in range(0, len(parts), 2):
                    parts[index] = fix_rtl_unicode_controls(parts[index])
                raw_text = "".join(parts)
                if _ass_plain_text(raw_text) != str(entry["text"]):
                    raise ValueError(f"Cannot safely apply RTL controls to ASS cue {dialogue_index + 1}.")
            else:
                raw_text = str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
        fields[indices["start"]] = str(entry["start"])
        fields[indices["end"]] = str(entry["end"])
        fields[indices["text"]] = raw_text
        lines[line_index] = "Dialogue: " + ",".join(fields)
    for line_index in sorted(
        (line_indices[index] for index in deleted_indices), reverse=True
    ):
        del lines[line_index]

    if len(entries) > len(retained_source_indices):
        new_lines = []
        for entry in entries[len(retained_source_indices):]:
            fields = [_default_ass_field(field, entry, style_name) for field in event_format]
            new_lines.append("Dialogue: " + ",".join(fields))
        lines.extend(new_lines)

    newline = document["newline"]
    return newline.join(lines) + (newline if document["_text"].endswith(("\n", "\r")) else "")


def write_document(path, entries, expected_sha256=None, deleted_indices=None):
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
        text = _format_ass(document, entries, deleted_indices=deleted_indices)
    _atomic_write(path, text, document["has_bom"])
    return read_document(path)


def write_staged_document(document, path, entries, expected_sha256):
    path = Path(path)
    if path.exists():
        if expected_sha256 is None or _sha256(path) != expected_sha256:
            raise ValueError("Subtitle changed on disk since it was loaded; reload before saving.")
    elif expected_sha256 is not None:
        raise ValueError("Subtitle was removed from disk; reload before saving.")
    if document["format"] == "srt":
        text = _format_srt(entries, document["newline"])
    else:
        _validate_entries(entries, "ass")
        lines = document["_text"].splitlines()
        line_indices = document["line_indices"]
        event_format = document["event_format"]
        style_match = re.search(r"(?im)^Style:\s*([^,\r\n]+)", document["_text"])
        style_name = style_match.group(1).strip() if style_match else "Default"
        dialogue_lines = []
        used_indices = set()
        for entry in entries:
            source_index = entry.get("_source_index")
            if source_index is None:
                fields = [_default_ass_field(field, entry, style_name) for field in event_format]
                dialogue_lines.append("Dialogue: " + ",".join(fields))
            else:
                if (
                    not isinstance(source_index, int)
                    or source_index < 0
                    or source_index >= len(line_indices)
                    or source_index in used_indices
                ):
                    raise ValueError("Invalid source cue in staged subtitle.")
                used_indices.add(source_index)
                dialogue_lines.append(lines[line_indices[source_index]])
        dialogue_iter = iter(dialogue_lines)
        old_lines = set(line_indices)
        rebuilt = []
        for index, line in enumerate(lines):
            if index in old_lines:
                replacement = next(dialogue_iter, None)
                if replacement is not None:
                    rebuilt.append(replacement)
                if index == line_indices[-1]:
                    rebuilt.extend(dialogue_iter)
            else:
                rebuilt.append(line)
        if not line_indices and dialogue_lines:
            in_events = False
            insertion = len(rebuilt)
            for index, line in enumerate(rebuilt):
                stripped = line.strip()
                if stripped.startswith("["):
                    if in_events:
                        insertion = index
                        break
                    in_events = stripped.casefold() == "[events]"
                elif in_events and stripped.casefold().startswith("format:"):
                    insertion = index + 1
            rebuilt[insertion:insertion] = dialogue_lines
        newline = document["newline"]
        template_text = newline.join(rebuilt) + (
            newline if document["_text"].endswith(("\n", "\r")) else ""
        )
        parsed, event_format, line_indices = _parse_ass(template_text)
        template = dict(
            document,
            _text=template_text,
            entries=parsed,
            event_format=event_format,
            line_indices=line_indices,
        )
        text = _format_ass(template, entries)
    _atomic_write(path, text, document["has_bom"], expected_sha256=expected_sha256)
    saved = read_document(path)
    payload = (b"\xef\xbb\xbf" if document["has_bom"] else b"") + text.encode("utf-8")
    saved["_written_sha256"] = hashlib.sha256(payload).hexdigest()
    return saved


def insert_document_entry(path, entry, index, expected_sha256=None):
    document = read_document(path)
    if expected_sha256 and _sha256(path) != expected_sha256:
        raise ValueError("Subtitle changed on disk since it was loaded; reload before saving.")
    if index < 0 or index > len(document["entries"]):
        raise ValueError("Subtitle insertion index is outside the document.")
    if document["format"] == "srt":
        entries = list(document["entries"])
        entries.insert(index, dict(entry))
        return write_document(path, entries, expected_sha256=expected_sha256)

    _validate_entries([entry], "ass")
    event_format = document["event_format"]
    style_match = re.search(r"(?im)^Style:\s*([^,\r\n]+)", document["_text"])
    style_name = style_match.group(1).strip() if style_match else "Default"
    fields = [
        _default_ass_field(field, entry, style_name)
        for field in event_format
    ]
    line = "Dialogue: " + ",".join(fields)
    lines = document["_text"].splitlines()
    line_indices = document["line_indices"]
    if index < len(line_indices):
        insertion_line = line_indices[index]
    elif line_indices:
        insertion_line = line_indices[-1] + 1
    else:
        in_events = False
        insertion_line = len(lines)
        for line_number, source_line in enumerate(lines):
            stripped = source_line.strip()
            if stripped.startswith("["):
                if in_events:
                    insertion_line = line_number
                    break
                in_events = stripped.casefold() == "[events]"
            elif in_events and stripped.casefold().startswith("format:"):
                insertion_line = line_number + 1
    lines.insert(insertion_line, line)
    newline = document["newline"]
    text = newline.join(lines)
    if document["_text"].endswith(("\n", "\r")):
        text += newline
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


def _timings_match(start, fixed_start, fixed_end):
    return abs(start - fixed_start) <= 0.05 or fixed_start - 0.75 <= start <= fixed_end + 0.75


def _is_represented(generated_entry, fixed_entries):
    start = timestamp_to_seconds(generated_entry["start"])
    for fixed_entry in fixed_entries:
        fixed_start = timestamp_to_seconds(fixed_entry["start"])
        fixed_end = timestamp_to_seconds(fixed_entry["end"])
        if _timings_match(start, fixed_start, fixed_end):
            return True
    return False


def align_fixed_entries(generated_entries, fixed_entries, deleted_cues=None, allow_missing=False, populate_rtl=False):
    deleted_cues = deleted_cues or {}
    candidates = []
    fixed_times = [
        (timestamp_to_seconds(entry["start"]), timestamp_to_seconds(entry["end"]))
        for entry in fixed_entries
    ]
    for generated_index, generated_entry in enumerate(generated_entries):
        if generated_index + 1 in deleted_cues:
            continue
        start = timestamp_to_seconds(generated_entry["start"])
        for fixed_index, (fixed_start, fixed_end) in enumerate(fixed_times):
            if _timings_match(start, fixed_start, fixed_end):
                distance = abs(start - fixed_start)
                candidates.append((distance, generated_index, fixed_index))
    matches = {}
    used_fixed = set()
    for _distance, generated_index, fixed_index in sorted(candidates):
        if generated_index not in matches and fixed_index not in used_fixed:
            matches[generated_index] = fixed_index
            used_fixed.add(fixed_index)
    aligned = []
    for index, generated_entry in enumerate(generated_entries, start=1):
        if index in deleted_cues:
            aligned.append({
                "start": generated_entry["start"],
                "end": generated_entry["end"],
                "text": "[Deleted]",
                "_deleted": True,
                "_source_index": deleted_cues[index].get("_source_index"),
                "_settings": deleted_cues[index].get("_settings", ""),
            })
            continue
        matching_index = matches.get(index - 1)
        if matching_index is None:
            if not allow_missing:
                raise ValueError(
                    f"No _fixed cue corresponds to generated cue {index}."
                )
            entry = dict(generated_entry, _source_index=None)
            if populate_rtl:
                entry["text"] = fix_rtl_unicode_controls(entry["text"])
            aligned.append(entry)
        else:
            aligned.append(fixed_entries[matching_index])
    aligned.extend(entry for index, entry in enumerate(fixed_entries) if index not in used_fixed)
    return aligned


def sync_fixed(generated_path, fixed_path, deleted_cues=None):
    deleted_cues = deleted_cues or {}
    generated = read_document(generated_path)
    fixed_path = Path(fixed_path)
    if generated["format"] != fixed_path.suffix.lower().lstrip("."):
        raise ValueError("Generated and _fixed subtitle formats must match.")
    created = False
    if not fixed_path.exists():
        try:
            with open(fixed_path, "xb") as fixed_stream:
                with open(generated_path, "rb") as generated_stream:
                    shutil.copyfileobj(generated_stream, fixed_stream)
            shutil.copystat(generated_path, fixed_path)
        except FileExistsError:
            pass
        else:
            created = True
            if not deleted_cues:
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
    deleted_fixed_indices = set()
    for cue in deleted_cues.values():
        fixed_start = cue.get("fixed_start") or cue.get("start")
        if not fixed_start:
            continue
        target_seconds = timestamp_to_seconds(fixed_start)
        match = next(
            (
                index for index, fixed_entry in enumerate(fixed["entries"])
                if index not in deleted_fixed_indices and abs(
                    timestamp_to_seconds(fixed_entry["start"]) - target_seconds
                ) <= 0.05
            ),
            None,
        )
        if match is not None:
            deleted_fixed_indices.add(match)
    fixed_entries = [
        entry for index, entry in enumerate(fixed["entries"])
        if index not in deleted_fixed_indices
    ]
    additions = [
        entry for index, entry in enumerate(generated["entries"], start=1)
        if index not in deleted_cues and not _is_represented(entry, fixed_entries)
    ]
    if len(fixed_entries) != len(fixed["entries"]) or additions:
        combined = fixed_entries + additions
        write_document(
            fixed_path,
            combined,
            expected_sha256=fixed_hash,
            deleted_indices=deleted_fixed_indices,
        )
    return {
        "created": created,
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
