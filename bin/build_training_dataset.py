#!/usr/bin/env python3
"""
Stage 2 of the local Surya fine-tuning dataset builder.

extract_subs.py (Stage 1) saves, for each video it processes with
--training-data-dir set, a per-video folder of representative OCR frames
plus a manifest.jsonl snapshotting the text that was in the subtitle file at the
end of that run.

This script (Stage 2) is run afterwards, once you've reviewed/hand-
corrected any of those subtitle files (in particular retyping lines flagged
with OCR_REVIEW_MARKER). It re-reads each video's current subtitle file (not the
frozen manifest text), matches entries back to their saved frame images by
index, drops any entry still flagged as OCR-uncertain, and consolidates
everything across however many videos into one combined local dataset in
the HuggingFace "imagefolder" convention: an images/ folder plus a
metadata.jsonl with one {"file_name": ..., "text": ...} record per row.
The combined dataset is consumed by fine_tune_surya.py.

Usage:
    python build_training_dataset.py --training-data-dir TRAIN_DIR \
        --mapping mapping.json --output-dir TRAIN_DIR/_dataset

--mapping is a JSON file: {"<video-basename>": "<path to that video's
current .srt or .ass>", ...}. The GUI generates this automatically (it already
knows, from the output-location settings, where each subtitle file
currently lives); for manual/CLI use you can write this file by hand.
"""
import argparse
import json
import os
import shutil
import sys

from extract_subs import OCR_REVIEW_MARKER, read_ass, read_srt
from subtitle_editor_io import strip_rtl_unicode_controls


def parse_subtitle(path):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".ass":
        return read_ass(path)
    if extension == ".srt":
        return read_srt(path)
    raise ValueError(f"Unsupported subtitle format: {path}")


def build_dataset(training_data_dir, mapping, output_dir):
    images_out = os.path.join(output_dir, "images")
    os.makedirs(images_out, exist_ok=True)
    metadata_path = os.path.join(output_dir, "metadata.jsonl")

    total_included = 0
    total_skipped_flagged = 0
    report = []

    with open(metadata_path, "w", encoding="utf-8") as meta_f:
        for video_basename, srt_path in mapping.items():
            video_dir = os.path.join(training_data_dir, video_basename)
            manifest_path = os.path.join(video_dir, "manifest.jsonl")
            if not os.path.isfile(manifest_path):
                report.append(f"[skip] {video_basename}: no manifest.jsonl found under {video_dir}")
                continue
            if not srt_path or not os.path.isfile(srt_path):
                report.append(f"[skip] {video_basename}: subtitle file not found at {srt_path!r}")
                continue

            manifest_entries = []
            with open(manifest_path, "r", encoding="utf-8") as mf:
                for line in mf:
                    line = line.strip()
                    if line:
                        manifest_entries.append(json.loads(line))

            subtitle_entries = parse_subtitle(srt_path)

            if len(subtitle_entries) != len(manifest_entries):
                report.append(
                    f"[skip] {video_basename}: subtitle file has {len(subtitle_entries)} entries but "
                    f"manifest has {len(manifest_entries)} - the line count no longer "
                    f"matches (entries were added/removed/split since this was "
                    f"harvested), so index-based matching can't be trusted. Re-run "
                    f"extraction with --training-data-dir for this video if you want "
                    f"its (corrected) lines included."
                )
                continue

            included = 0
            skipped_flagged = 0
            for manifest_entry, (_, _, subtitle_text) in zip(manifest_entries, subtitle_entries):
                subtitle_text = strip_rtl_unicode_controls(subtitle_text)
                if subtitle_text.startswith(OCR_REVIEW_MARKER):
                    skipped_flagged += 1
                    continue
                src_image = os.path.join(video_dir, manifest_entry["file_name"])
                if not os.path.isfile(src_image):
                    report.append(
                        f"[warn] {video_basename}: missing image {src_image}, skipping that entry"
                    )
                    continue
                out_name = f"{video_basename}_{manifest_entry['index']:05d}.png"
                shutil.copyfile(src_image, os.path.join(images_out, out_name))
                meta_f.write(json.dumps({
                    "file_name": os.path.join("images", out_name).replace("\\", "/"),
                    "text": subtitle_text,
                }, ensure_ascii=False) + "\n")
                included += 1

            total_included += included
            total_skipped_flagged += skipped_flagged
            report.append(
                f"[ok]   {video_basename}: {included} example(s) included"
                + (f", {skipped_flagged} still-flagged line(s) skipped" if skipped_flagged else "")
            )

    return total_included, total_skipped_flagged, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--training-data-dir", required=True,
        help="Root folder passed as --training-data-dir to extract_subs.py "
             "(contains one subfolder per video with images/ + manifest.jsonl).",
    )
    ap.add_argument(
        "--mapping", required=True,
        help="JSON file mapping each video's basename to the full path of "
             "its current (possibly hand-corrected) .srt file.",
    )
    ap.add_argument(
        "--output-dir", required=True,
        help="Where to write the consolidated dataset (images/ + metadata.jsonl).",
    )
    args = ap.parse_args()

    with open(args.mapping, "r", encoding="utf-8-sig") as f:
        mapping = json.load(f)

    if not mapping:
        print("No videos in mapping file - nothing to do.")
        sys.exit(1)

    total_included, total_skipped_flagged, report = build_dataset(
        args.training_data_dir, mapping, args.output_dir
    )

    print("\n".join(report))
    print(
        f"\nDone. {total_included} training example(s) written to {args.output_dir} "
        f"({total_skipped_flagged} still-flagged line(s) excluded)."
    )


if __name__ == "__main__":
    main()
