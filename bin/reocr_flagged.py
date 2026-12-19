#!/usr/bin/env python3
"""
Re-OCR only the lines an existing .srt already flagged with
OCR_REVIEW_MARKER ("[OCR UNCERTAIN - please review/retype this line]"),
using GPT-4o (or another OpenAI vision model) instead of whatever engine
originally produced the file.

Surya/Tesseract read pixels with no real "understanding" of the
language, so they sometimes confidently misread the selected language
in an ambiguous frame (e.g. a subtitle caught mid-fade). A real
vision model looking at the same frame(s) can often get these right
where the local LLM text-correction pass can't, since that pass never
sees the image at all - it's only guessing from already-wrong text.

This is meant as a cheap, targeted second pass: instead of re-running
the whole episode through the (paid, slower) openai engine, it only
spends API calls on the handful of lines that were already flagged as
uncertain.

Usage:
    python reocr_flagged.py <video> <subtitle_path> --crop x,y,w,h \
        [--openai-model gpt-4o] [--consensus-frames 3]

Requires OPENAI_API_KEY to be set in the environment (same requirement
as extract_subs.py's --engine openai).
"""
import argparse
import os
import re
import shutil
import sys
import tempfile

from extract_subs import (
    OCR_REVIEW_MARKER,
    _has_selected_language,
    _looks_garbled,
    emit_range_checkpoint,
    fmt_ts,
    ocr_openai,
    read_subtitles,
    run,
    write_subtitles,
)
from subtitle_editor_io import strip_rtl_unicode_controls

SRT_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})")


def parse_srt_time(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    """Parse an .srt file into a list of {start, end, text} dicts, in
    file order. `text` may be multi-line and may start with
    OCR_REVIEW_MARKER on its own first line."""
    with open(path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    entries = []
    for block in content.strip().split("\n\n"):
        lines = block.strip("\n").split("\n")
        if len(lines) < 2:
            continue
        m = SRT_TIME_RE.search(lines[1])
        if not m:
            continue
        start = parse_srt_time(*m.groups()[0:4])
        end = parse_srt_time(*m.groups()[4:8])
        text = "\n".join(lines[2:])
        entries.append({"start": start, "end": end, "text": text})
    return entries


def write_srt(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entries, start=1):
            f.write(f"{i}\n{fmt_ts(e['start'])} --> {fmt_ts(e['end'])}\n{e['text']}\n\n")


def is_flagged(entry):
    first_line = strip_rtl_unicode_controls(entry["text"].split("\n", 1)[0]).strip()
    return first_line == OCR_REVIEW_MARKER


def extract_one_frame(video, t, crop, out_path):
    x, y, w, h = crop
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(max(t, 0.0)),
        "-i", video,
        "-vf", f"crop={w}:{h}:{x}:{y}",
        "-frames:v", "1",
        out_path,
    ]
    run(cmd)


def extract_consensus_frames(video, start, end, crop, out_dir, idx, n):
    """Grab n frames spread across [start, end] (or just the midpoint if
    n <= 1 or the interval is too short to usefully spread them out)."""
    duration = max(end - start, 0.0)
    if n <= 1 or duration < 0.2:
        times = [(start + end) / 2.0]
    else:
        times = [start + duration * (j + 1) / (n + 1) for j in range(n)]

    paths = []
    for j, t in enumerate(times):
        out_path = os.path.join(out_dir, f"seg{idx:05d}_{j}.png")
        try:
            extract_one_frame(video, t, crop, out_path)
        except Exception as e:
            print(f"  [warn] frame grab failed at t={t:.2f}s ({e!r}); skipping that frame.")
            continue
        if os.path.isfile(out_path):
            paths.append(out_path)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("srt_path")
    ap.add_argument("--crop", required=True, help="x,y,w,h crop box (same convention as select_crop.py).")
    ap.add_argument("--subtitle-color", default=None, help="Optional sampled subtitle fill color as R,G,B.")
    ap.add_argument("--language", choices=["he", "en"], default="he")
    ap.add_argument("--openai-model", default="gpt-4o")
    ap.add_argument("--consensus-frames", type=int, default=3)
    ap.add_argument("--notify-checkpoints", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    crop = tuple(int(v) for v in args.crop.split(","))
    if len(crop) != 4:
        print(f"ERROR: --crop must be 'x,y,w,h', got {args.crop!r}", file=sys.stderr)
        sys.exit(1)

    subtitle_color = None
    if args.subtitle_color:
        try:
            subtitle_color = tuple(int(value) for value in args.subtitle_color.split(","))
        except ValueError:
            print("ERROR: --subtitle-color must be 'R,G,B', e.g. 255,240,40.", file=sys.stderr)
            sys.exit(2)
        if len(subtitle_color) != 3 or any(value < 0 or value > 255 for value in subtitle_color):
            print("ERROR: --subtitle-color must contain three integers from 0 to 255.", file=sys.stderr)
            sys.exit(2)

    subtitle_format = os.path.splitext(args.srt_path)[1].lower().lstrip(".")
    if subtitle_format not in {"srt", "ass"}:
        ap.error("Subtitle file must have an .srt or .ass extension.")
    try:
        parsed_entries = read_subtitles(args.srt_path, subtitle_format)
    except ValueError as exc:
        ap.error(f"Cannot parse subtitle file: {exc}")
    entries = [
        {"start": start, "end": end, "text": text}
        for start, end, text in parsed_entries
    ]
    flagged = [i for i, e in enumerate(entries) if is_flagged(e)]

    if not flagged:
        print(f"No flagged lines found in {args.srt_path} (marker: {OCR_REVIEW_MARKER!r}) - nothing to do.")
        return

    print(f"Found {len(flagged)}/{len(entries)} flagged line(s). Re-OCR-ing with {args.openai_model} ...")

    backup_path = args.srt_path + ".bak"
    shutil.copyfile(args.srt_path, backup_path)
    print(f"Backed up original to {backup_path}")

    tmp_dir = tempfile.mkdtemp(prefix="reocr_flagged_")
    fixed = 0
    still_uncertain = 0
    try:
        for n, i in enumerate(flagged, start=1):
            e = entries[i]
            frames = extract_consensus_frames(
                args.video, e["start"], e["end"], crop, tmp_dir, i, args.consensus_frames
            )
            if not frames:
                print(f"[GPT4o reocr {n}/{len(flagged)}] entry {i + 1}: could not extract any frame; leaving flagged.")
                still_uncertain += 1
                continue

            try:
                new_text = ocr_openai(
                    frames, model=args.openai_model, subtitle_color=subtitle_color,
                    language=args.language,
                )
            except Exception as ex:
                print(f"[GPT4o reocr {n}/{len(flagged)}] entry {i + 1}: GPT-4o OCR call failed ({ex!r}); leaving flagged.")
                still_uncertain += 1
                continue

            if (
                new_text
                and _has_selected_language(new_text, args.language)
                and not _looks_garbled(new_text, language=args.language)
            ):
                print(f"[GPT4o reocr {n}/{len(flagged)}] entry {i + 1}: fixed -> {new_text!r}")
                entries[i]["text"] = new_text
                fixed += 1
                if args.notify_checkpoints:
                    write_subtitles(
                        args.srt_path,
                        [(entry["start"], entry["end"], entry["text"]) for entry in entries],
                        subtitle_format,
                    )
                    emit_range_checkpoint(args.srt_path)
            else:
                print(f"[GPT4o reocr {n}/{len(flagged)}] entry {i + 1}: still uncertain after GPT-4o re-OCR.")
                entries[i]["text"] = OCR_REVIEW_MARKER
                still_uncertain += 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    write_subtitles(
        args.srt_path,
        [(entry["start"], entry["end"], entry["text"]) for entry in entries],
        subtitle_format,
    )
    print(
        f"\nDone. Fixed {fixed}/{len(flagged)} flagged line(s); "
        f"{still_uncertain} still need manual review."
    )
    print(f"Wrote updated {args.srt_path} (original backed up at {backup_path}).")


if __name__ == "__main__":
    main()
