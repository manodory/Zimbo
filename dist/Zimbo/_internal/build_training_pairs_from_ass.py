#!/usr/bin/env python3
"""
Backfill a Surya fine-tuning dataset directly from hand-corrected .ass
subtitle files, bypassing the normal "Phase 1 collect while running" flow
entirely.

Normally (see extract_subs.py's --training-data-dir / README's "Building
a Surya training dataset") you'd collect representative frames during a
live OCR run, then hand-correct the resulting .srt. This script is for
the case where you already have ground-truth text some other way - e.g.
you corrected OCR output into a separate .ass file (as with a video
editor/subtitle tool) while the original .srt (with its errors) is still
sitting next to it. No OCR, no manifest matching, no .srt editing needed:
this reads the .ass text directly as already-final ground truth and
re-extracts one frame per line straight from the source video.

For each <basename>.ass found alongside a same-named <basename>.mp4 under
--videos-dir, this:
  1. Parses the .ass file's Dialogue lines (handling the \\N line-break
     marker and stray RTL control characters .ass uses for Hebrew).
  2. Looks up that video's existing crop box from
     <crops-dir>/<basename>.txt (the same file select_crop.py/Gui.ps1
     already wrote when you originally processed this video - no need to
     re-pick it).
  3. Grabs a single representative frame per line directly from the
     video (seeked to the midpoint of that line's start/end), cropped to
     the subtitle region.
  4. Writes everything into the same images/ + metadata.jsonl
     "imagefolder" convention build_training_dataset.py's Stage 2
     produces, so the result is immediately usable with
     datasets.load_dataset("imagefolder", data_dir=...) and can simply be
     merged (copy images, concatenate metadata.jsonl) with whatever you
     collect from future normal runs.

Usage:
    python build_training_pairs_from_ass.py --videos-dir videos \
        --crops-dir crops --output-dir training_data/_dataset_from_ass
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

from extract_subs import get_video_resolution, run


def parse_ass_time(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_ass(path):
    """Parse an .ass file's Dialogue lines into a list of
    (start, end, text) tuples, in file order."""
    entries = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.startswith("Dialogue:"):
                continue
            # Dialogue: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
            # Text itself may contain commas, so cap the split at 9.
            parts = line[len("Dialogue:"):].split(",", 9)
            if len(parts) < 10:
                continue
            start, end, text = parts[1].strip(), parts[2].strip(), parts[9]
            text = (
                text.replace("\\N", "\n")
                .replace("\u200f", "")  # RTL mark
                .replace("\u202b", "")  # RTL embedding
                .replace("\u202c", "")  # pop directional formatting
                .strip()
            )
            text = re.sub(r"\{[^}]*\}", "", text)
            if not text:
                continue
            entries.append((parse_ass_time(start), parse_ass_time(end), text))
    return entries


def load_crop(crops_dir, basename):
    crop_path = os.path.join(crops_dir, f"{basename}.txt")
    if not os.path.isfile(crop_path):
        return None
    with open(crop_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    x, y, w, h = (int(v) for v in raw.split(","))
    return x, y, w, h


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


def process_episode(video_path, ass_path, crops_dir, images_out, meta_f, basename):
    entries = parse_ass(ass_path)
    if not entries:
        print(f"[skip] {basename}: no usable Dialogue lines found in {ass_path}")
        return 0

    crop = load_crop(crops_dir, basename)
    if crop is None:
        print(f"[skip] {basename}: no crop box found under {crops_dir} "
              f"(expected {basename}.txt) - pick one with select_crop.py first.")
        return 0

    try:
        vid_w, vid_h = get_video_resolution(video_path)
        x, y, w, h = crop
        if x + w > vid_w or y + h > vid_h:
            print(f"[skip] {basename}: crop box {crop} doesn't fit this video's "
                  f"{vid_w}x{vid_h} frame.")
            return 0
    except subprocess.CalledProcessError:
        pass  # Let ffmpeg itself surface any real problem below.

    included = 0
    for i, (t_start, t_end, text) in enumerate(entries, start=1):
        mid = (t_start + t_end) / 2.0
        image_name = f"{basename}_{i:05d}.png"
        out_path = os.path.join(images_out, image_name)
        try:
            extract_one_frame(video_path, mid, crop, out_path)
        except subprocess.CalledProcessError as e:
            print(f"  [warn] {basename} line {i}: ffmpeg failed ({e!r}); skipping.")
            continue
        if not os.path.isfile(out_path):
            print(f"  [warn] {basename} line {i}: no frame written; skipping.")
            continue
        meta_f.write(json.dumps({
            "file_name": os.path.join("images", image_name).replace("\\", "/"),
            "text": text,
        }, ensure_ascii=False) + "\n")
        included += 1

    print(f"[ok]   {basename}: {included}/{len(entries)} line(s) included")
    return included


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos-dir", default="videos",
                     help="Folder containing <basename>.mp4 + <basename>.ass pairs.")
    ap.add_argument("--crops-dir", default="crops",
                     help="Folder containing <basename>.txt crop box files "
                          "(same convention as select_crop.py/Gui.ps1/Run-Batch.ps1).")
    ap.add_argument("--output-dir", required=True,
                     help="Where to write the dataset (images/ + metadata.jsonl).")
    ap.add_argument("--ass-file",
                    help="Process only this ASS file instead of every ASS file in --videos-dir.")
    ap.add_argument("--video-file",
                    help="Video paired with --ass-file; required when --ass-file is used.")
    args = ap.parse_args()

    if bool(args.ass_file) != bool(args.video_file):
        ap.error("--ass-file and --video-file must be supplied together")

    images_out = os.path.join(args.output_dir, "images")
    os.makedirs(images_out, exist_ok=True)
    metadata_path = os.path.join(args.output_dir, "metadata.jsonl")

    ass_paths = (
        [args.ass_file]
        if args.ass_file
        else sorted(glob.glob(os.path.join(args.videos_dir, "*.ass")))
    )
    if not ass_paths:
        print(f"No .ass files found under {args.videos_dir}.")
        sys.exit(1)

    total = 0
    with open(metadata_path, "w", encoding="utf-8") as meta_f:
        for ass_path in ass_paths:
            basename = os.path.splitext(os.path.basename(
                args.video_file if args.ass_file else ass_path
            ))[0]
            video_path = (
                args.video_file
                if args.ass_file
                else os.path.join(args.videos_dir, f"{basename}.mp4")
            )
            if not os.path.isfile(video_path):
                print(f"[skip] {basename}: no matching video at {video_path}")
                continue
            total += process_episode(
                video_path, ass_path, args.crops_dir, images_out, meta_f, basename
            )

    print(f"\nDone. {total} training example(s) written to {args.output_dir}.")


if __name__ == "__main__":
    main()
