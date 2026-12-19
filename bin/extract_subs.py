#!/usr/bin/env python3
"""
Hard-coded (burned-in) subtitle extractor with Hebrew or English OCR.

Pipeline:
 1. ffmpeg extracts frames (cropped to the subtitle region) at a fixed sample rate.
 2. Consecutive frames are compared (perceptual diff on the cropped region) to find
    subtitle change boundaries (appear / change / disappear).
  3. Representative frames per stable subtitle segment are OCR'd with the selected language.
  4. Conflicting or failed reads are retried and preserved for manual review.
  5. Segments are written out as a timed SRT or ASS subtitle file.

Usage:
    python extract_subs.py <video> <output-subtitle> [--output-format srt|ass]
        [--start SEC] [--duration SEC] [--fps N] [--resume]
        [--interactive-review]
"""
import argparse
import gc
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import difflib

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

from caption_metadata import write_caption_crop_mapping
from subtitle_editor_io import (
    ASS_HEADER, OCR_REVIEW_MARKER, SubtitleInlineFormattingError, read_document, timestamp_to_seconds, write_staged_document,
)

os.environ.setdefault(
    "MODEL_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
)

TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Subtitle crop box within the 1920x1080 frame (x, y, w, h).
# Covers the lower-center area where burned-in captions appear (2 lines max).
CROP = (260, 760, 1400, 300)


def run(cmd, show_output=False):
    if show_output:
        # Let the child process print straight to this console so the user
        # sees its own live progress/messages. ffmpeg writes its banner and
        # -stats progress to stderr; merging it into stdout (rather than
        # leaving it on the inherited stderr handle) keeps PowerShell from
        # wrapping each line as a (non-fatal) NativeCommandError.
        subprocess.run(cmd, check=True, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True, capture_output=True)


def get_video_resolution(video):
    """Return (width, height) of the video's first stream via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        video,
    ]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
    w_str, h_str = out.split("x")
    return int(w_str), int(h_str)


def extract_frames(video, frames_dir, start, duration, fps, crop=CROP):
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)
    x, y, w, h = crop
    try:
        vid_w, vid_h = get_video_resolution(video)
        if x + w > vid_w or y + h > vid_h:
            raise ValueError(
                f"Crop box {crop} (x,y,w,h) does not fit inside the video's "
                f"{vid_w}x{vid_h} frame. Re-run select_crop.py against this "
                f"video to pick a matching region, or pass --crop explicitly."
            )
    except subprocess.CalledProcessError:
        pass  # ffprobe unavailable/failed; let ffmpeg surface any real problem.
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-t", str(duration),
        "-i", video,
        "-vf", f"crop={w}:{h}:{x}:{y},fps={fps}",
        "-stats",
        os.path.join(frames_dir, "f_%06d.png"),
    ]
    print(f"Running ffmpeg to extract frames (this prints its own live progress below) ...")
    t0 = time.time()
    run(cmd, show_output=True)
    print(f"ffmpeg finished in {_fmt_duration(time.time() - t0)}.")


def binarize(img: Image.Image, subtitle_color=None) -> np.ndarray:
    """Isolate subtitle strokes: bright fill immediately bordered by a
    dark outline, optionally including pixels near a user-sampled fill color.
    Plain bright background/clothing lacks that bordering dark halo, so this
    rejects false positives that a simple brightness threshold would pick up."""
    gray = ImageOps.grayscale(img)
    arr = np.array(gray, dtype=np.float32)

    fill = arr > 200
    if subtitle_color is not None:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        target = np.asarray(subtitle_color, dtype=np.float32)
        color_distance = np.sqrt(np.sum((rgb - target) ** 2, axis=2))
        fill |= (color_distance <= 70) & (arr >= 90)

    dark = arr < 90

    # Dilate the dark mask so we can test whether bright pixels sit right
    # next to a dark border (the subtitle outline).
    dark_dilated = ndimage.binary_dilation(dark, iterations=4)

    text_mask = fill & dark_dilated
    # Clean up isolated speckles.
    text_mask = ndimage.binary_opening(text_mask, iterations=1)

    return (text_mask.astype(np.uint8)) * 255


def text_coverage(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / mask.size


def diff_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """How much the subtitle text itself changed between two masks, as
    1 - IoU of the "on" (text) pixels. Normalizing by the union of active
    pixels (rather than the whole frame, which is mostly empty background)
    makes this sensitive to real caption changes even though text only
    covers a few percent of the crop."""
    a_on = a > 0
    b_on = b > 0
    union = np.count_nonzero(a_on | b_on)
    if union == 0:
        return 0.0
    inter = np.count_nonzero(a_on & b_on)
    return 1.0 - (inter / union)


@dataclass
class Segment:
    start_frame: int
    end_frame: int
    mid_frame_path: str
    consensus_frame_paths: list = None


def find_segments(frames_dir, fps, min_coverage=0.0015, gap_tolerance=2,
                   change_thresh=0.35, confirm_frames=2, consensus_frames=3):
    """Find contiguous frame ranges that contain subtitle text.

    Two distinct things are handled:
      1. Short no-text gaps (a frame or two of dropout) are bridged so a
         single caption isn't split into multiple segments.
      2. If the on-screen text CHANGES while text is continuously present
         (one caption cuts straight to another, with no blank frame between
         them), that is detected by comparing each frame's mask against the
         reference mask of the current segment. A change must persist for
         `confirm_frames` consecutive frames before a split is confirmed,
         so brief encoder/flicker noise doesn't cause false splits.

    `consensus_frames` controls how many representative frames per segment
    are kept for multi-frame-consensus OCR engines (openai/surya). Lower
    values trade some robustness-to-blur for speed (fewer OCR calls).
    """
    files = sorted(os.listdir(frames_dir))
    masks = []
    for fname in files:
        img = Image.open(os.path.join(frames_dir, fname))
        masks.append(binarize(img))

    has_text = [text_coverage(m) > min_coverage for m in masks]

    segments = []
    seg_start = None
    seg_end = None
    gap = 0
    ref_mask = None
    pending_start = None
    pending_count = 0

    for i, ht in enumerate(has_text):
        if ht:
            gap = 0
            if seg_start is None:
                seg_start = i
                seg_end = i
                ref_mask = masks[i]
                pending_start = None
                pending_count = 0
                continue

            d = diff_ratio(masks[i], ref_mask)
            if d > change_thresh:
                if pending_start is None:
                    pending_start = i
                pending_count += 1
                if pending_count >= confirm_frames:
                    # Confirmed real caption change: close the old segment
                    # right before the change started, open a new one there.
                    segments.append(Segment(seg_start, pending_start - 1, ""))
                    seg_start = pending_start
                    seg_end = i
                    ref_mask = masks[i]
                    pending_start = None
                    pending_count = 0
                else:
                    seg_end = i
            else:
                pending_start = None
                pending_count = 0
                seg_end = i
        elif seg_start is not None:
            gap += 1
            if gap > gap_tolerance:
                segments.append(Segment(seg_start, seg_end, ""))
                seg_start = None
                seg_end = None
                ref_mask = None
                pending_start = None
                pending_count = 0
                gap = 0
    if seg_start is not None:
        segments.append(Segment(seg_start, seg_end, ""))

    # Keep the highest-coverage frame for Tesseract, but spread vision OCR
    # samples across the segment so a brief overlay cannot dominate every
    # consensus frame.
    for seg in segments:
        frame_range = list(range(seg.start_frame, seg.end_frame + 1))
        ranked = sorted(frame_range, key=lambda i: text_coverage(masks[i]), reverse=True)
        best_i = ranked[0]
        seg.mid_frame_path = os.path.join(frames_dir, files[best_i])

        candidates = [best_i]
        target_count = min(consensus_frames, len(frame_range))
        while len(candidates) < target_count:
            next_i = max(
                (i for i in frame_range if i not in candidates),
                key=lambda i: (
                    min(abs(i - chosen) for chosen in candidates),
                    text_coverage(masks[i]),
                ),
            )
            candidates.append(next_i)
        candidates.sort()
        seg.consensus_frame_paths = [os.path.join(frames_dir, files[i]) for i in candidates]

    return segments


def merge_duplicate_entries(entries, similarity_thresh=0.93, max_gap_s=0.6, min_len_for_fuzzy=8):
    """Merge consecutive subtitle entries whose OCR text is near-identical
    (the same caption re-detected across several segments, e.g. due to a
    brief flicker/encoder-noise false split) into one entry spanning the
    full time range.

    Two different real captions should never be merged into one, so this
    additionally requires the same number of lines, and for short text
    only accepts an exact (line-by-line, whitespace-trimmed) match rather
    than a fuzzy ratio: SequenceMatcher's ratio on short strings can spike
    above the threshold for two genuinely different short lines (e.g. two
    different one-word captions), which previously risked silently
    collapsing two distinct captions into one.
    """
    if not entries:
        return entries
    merged = [list(entries[0])]
    for entry in entries[1:]:
        t_start, t_end, text = entry[0], entry[1], entry[2]
        prev = merged[-1]
        # Flagged "needs manual review" lines are never merged with
        # anything (including each other) - their shared marker prefix
        # would otherwise inflate the fuzzy-similarity ratio between two
        # genuinely different unresolved captions.
        is_flagged = text.startswith(OCR_REVIEW_MARKER) or prev[2].startswith(OCR_REVIEW_MARKER)
        same_line_count = text.count("\n") == prev[2].count("\n")
        shorter_len = min(len(text), len(prev[2]))
        if is_flagged:
            is_match = False
        elif shorter_len < min_len_for_fuzzy:
            is_match = text.strip() == prev[2].strip()
        else:
            ratio = difflib.SequenceMatcher(None, prev[2], text).ratio()
            is_match = ratio >= similarity_thresh
        if same_line_count and is_match and (t_start - prev[1]) <= max_gap_s:
            prev[1] = t_end
            if len(text) > len(prev[2]):
                prev[2] = text
                if len(entry) > 3:
                    while len(prev) <= 3:
                        prev.append(None)
                    prev[3] = entry[3]
        else:
            merged.append(list(entry))
    return [tuple(m) for m in merged]


def preprocess_for_tesseract(image_path: str, subtitle_color=None) -> str:
    """Upscale + isolate text strokes so Tesseract gets a clean, high-res,
    black-on-white image instead of the noisy video frame. Tesseract does
    best with a hard binary mask since it has no contextual understanding
    of the stroke/outline the way a vision model does."""
    img = Image.open(image_path)
    mask = binarize(img, subtitle_color=subtitle_color)  # 255 = text stroke, 0 = background
    # Tesseract expects dark text on light background.
    inv = Image.fromarray(255 - mask).convert("L")
    scale = 3
    inv = inv.resize((inv.width * scale, inv.height * scale), Image.LANCZOS)
    inv = inv.filter(ImageFilter.MedianFilter(size=3))
    out_path = image_path + "_prep.png"
    inv.save(out_path)
    return out_path


def preprocess_for_vision(image_path: str, subtitle_color=None) -> str:
    """Prepare a crop for a vision-capable model. Unlike Tesseract, these
    models benefit from retaining grayscale/antialiasing detail (a harsh
    binary mask can erase thin strokes or merge similar-looking letters),
    so this only upscales and boosts contrast rather than thresholding."""
    source = Image.open(image_path).convert("RGB")
    rgb = np.asarray(source, dtype=np.float32)
    arr = np.asarray(source.convert("L"), dtype=np.float32)
    if subtitle_color is not None:
        target = np.asarray(subtitle_color, dtype=np.float32)
        color_distance = np.sqrt(np.sum((rgb - target) ** 2, axis=2))
        confidence = np.clip(1.0 - color_distance / 100.0, 0.0, 1.0) * 0.65
        confidence *= np.clip((arr - 40.0) / 80.0, 0.0, 1.0)
        arr += (255.0 - arr) * confidence
    # Stretch contrast using the 1st/99th percentile so stray bright/dark
    # outliers don't compress the useful range.
    lo, hi = np.percentile(arr, [1, 99])
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0, 1) * 255
    img = Image.fromarray(arr.astype(np.uint8))
    scale = 4
    img = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    img = img.filter(ImageFilter.SHARPEN)
    out_path = image_path + "_vprep.png"
    img.save(out_path)
    return out_path


def ocr_tesseract(image_path: str, subtitle_color=None, language: str = "he") -> str:
    prep_path = preprocess_for_tesseract(image_path, subtitle_color=subtitle_color)
    out_base = image_path + "_ocr"
    tesseract_language = "heb" if language == "he" else "eng"
    cmd = [TESSERACT, prep_path, out_base, "-l", tesseract_language, "--psm", "6"]
    run(cmd)
    txt_path = out_base + ".txt"
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    os.remove(txt_path)
    os.remove(prep_path)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


_SURYA_PREDICTORS = None


def _get_surya_predictors():
    """Lazily load Surya's local Hebrew-capable OCR models (foundation,
    recognition, detection). Fully offline/local - no API key, no per-call
    cost - but the models (~1.4GB) are downloaded once on first use and
    inference runs on CPU here, so it is slower per-frame than a cloud call."""
    global _SURYA_PREDICTORS
    if _SURYA_PREDICTORS is None:
        os.environ.setdefault("DISABLE_TQDM", "true")
        from surya.settings import settings as surya_settings
        surya_settings.DISABLE_TQDM = True

        # Cap CPU thread count: on an 8-thread CPU, letting PyTorch spin up
        # a worker per logical core multiplies per-thread allocator buffers
        # and was contributing to the CPU allocator running out of
        # contiguous memory on long runs. 4 threads keeps throughput
        # reasonable while cutting peak memory.
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 4))

        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        checkpoint = os.environ.get("SURYA_OCR_CHECKPOINT")
        foundation = FoundationPredictor(checkpoint=checkpoint or None)
        rec = RecognitionPredictor(foundation)
        det = DetectionPredictor()
        _SURYA_PREDICTORS = (rec, det)
    return _SURYA_PREDICTORS


def _ocr_surya_single_with_confidence(image_path: str, min_confidence: float = 0.4,
                                      subtitle_color=None, recognition_batch_size: int | None = None) -> tuple[str, float]:
    prep_path = preprocess_for_vision(image_path, subtitle_color=subtitle_color)
    img = Image.open(prep_path).convert("RGB")
    os.remove(prep_path)
    rec, det = _get_surya_predictors()
    preds = rec([img], task_names=["ocr_with_boxes"], det_predictor=det,
                recognition_batch_size=recognition_batch_size)
    lines = [
        (ln.text.strip(), float(ln.confidence))
        for ln in preds[0].text_lines
        if ln.text.strip() and ln.confidence >= min_confidence
    ]
    text = "\n".join(line for line, _ in lines)
    confidence = sum(score for _, score in lines) / len(lines) if lines else 0.0
    # Surya/torch tensors from this call can linger via reference cycles;
    # dropping refs and forcing a collection keeps peak CPU memory bounded
    # over hundreds of consecutive segments.
    del preds, img
    gc.collect()
    return text, confidence


def ocr_surya_single(image_path: str, min_confidence: float = 0.4,
                     subtitle_color=None) -> str:
    text, _ = _ocr_surya_single_with_confidence(
        image_path, min_confidence=min_confidence, subtitle_color=subtitle_color
    )
    return text


def _surya_consensus_text(text: str) -> str:
    text = " ".join(text.split())
    return re.sub(r"(?<=[?!])[ \t]*[=\-–—][ \t]*(?=[^\W\d_])", " -", text)


def _surya_hebrew_exclamation_consensus(readings, sampled_frame_count):
    if len(readings) < 3:
        return ""
    tokenized = []
    for text, _confidence in readings:
        lines = text.splitlines()
        words = [
            (re.sub(r"^\s*[-–—]\s*", "", line) if index else line).split()
            for index, line in enumerate(lines)
        ]
        tokenized.append(words)
    shape = [len(line) for line in tokenized[0]]
    if any([len(line) for line in words] != shape for words in tokenized):
        return ""

    required_votes = sampled_frame_count // 2 + 1
    expected = []
    saw_confusion = False
    for line_index, word_count in enumerate(shape):
        expected_line = []
        for word_index in range(word_count):
            words = [lines[line_index][word_index] for lines in tokenized]
            choices = set(words)
            if len(choices) == 1:
                expected_line.append(words[0])
                continue
            exclamations = [word for word in choices if word.endswith("!")]
            if len(choices) != 2 or len(exclamations) != 1:
                return ""
            winner = exclamations[0]
            base = winner[:-1]
            if (not re.fullmatch(r"[\u05d0-\u05ea]+", base)
                    or base + "י" not in choices
                    or words.count(winner) < required_votes):
                return ""
            expected_line.append(winner)
            saw_confusion = True
        expected.append(expected_line)
    if not saw_confusion:
        return ""
    matches = [
        reading for reading, words in zip(readings, tokenized)
        if words == expected
    ]
    return max(matches, key=lambda reading: reading[1])[0] if matches else ""


def ocr_surya(image_paths, subtitle_color=None, recognition_batch_size: int | None = None,
              consensus_selector=None) -> str:
    """OCR segment frames with Surya and return only a majority-supported read.

    A high confidence score from one frame is not enough to override
    contradictory readings from the same stable subtitle segment.
    """
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    sampled_frame_count = len(image_paths)
    readings = [
        _ocr_surya_single_with_confidence(
            p, subtitle_color=subtitle_color, recognition_batch_size=recognition_batch_size
        )
        for p in image_paths
    ]
    readings = [(text, confidence) for text, confidence in readings if text]
    if not readings:
        return ""
    if sampled_frame_count == 1:
        return readings[0][0]
    if len(readings) == 1:
        return ""

    clusters = []  # Each cluster contains (text, confidence) readings.
    for reading in readings:
        for cluster in clusters:
            cluster_text = _surya_consensus_text(cluster[0][0])
            reading_text = _surya_consensus_text(reading[0])
            if difflib.SequenceMatcher(
                None, cluster_text, reading_text
            ).ratio() >= 0.96:
                cluster.append(reading)
                break
        else:
            clusters.append([reading])
    clusters.sort(key=lambda cluster: (len(cluster), max(r[1] for r in cluster)), reverse=True)
    required_votes = sampled_frame_count // 2 + 1
    if len(clusters[0]) < required_votes:
        return _surya_hebrew_exclamation_consensus(readings, sampled_frame_count)
    if consensus_selector is not None:
        return consensus_selector(clusters[0])
    return max(clusters[0], key=lambda reading: reading[1])[0]


_OPENAI_CLIENT = None


def _get_openai_client():
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        from openai import OpenAI  # import lazily so Tesseract-only runs don't need it
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print(
                "ERROR: OPENAI_API_KEY environment variable is not set.\n"
                "Set it yourself, e.g. in PowerShell:\n"
                '  $env:OPENAI_API_KEY = "sk-..."\n'
                "or permanently with:\n"
                '  setx OPENAI_API_KEY "sk-..."',
                file=sys.stderr,
            )
            sys.exit(1)
        _OPENAI_CLIENT = OpenAI(api_key=api_key)
    return _OPENAI_CLIENT


def ocr_openai_single(image_path: str, client, model: str, subtitle_color=None,
                      language: str = "he") -> str:
    import base64

    prep_path = preprocess_for_vision(image_path, subtitle_color=subtitle_color)
    with open(prep_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    os.remove(prep_path)

    language_name = "Hebrew" if language == "he" else "English"
    prompt = (
        f"This image is a cropped, enlarged video frame that may contain "
        f"burned-in {language_name} subtitle text, up to two lines. Your task "
        f"is pure optical character recognition of the {language_name} text: "
        "output EXACTLY and ONLY the literal characters visible in the image, "
        "one output line per caption line, preserving line breaks and "
        "punctuation. Do not translate, paraphrase, summarize, or add "
        "commentary. Do not transcribe text in another language. Do not guess "
        "words that are not legible; if a character is unclear, transcribe "
        "your best single-character reading. If the image contains no readable "
        f"{language_name} text, output nothing."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=200,
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def ocr_openai(image_paths, model: str = "gpt-4o", subtitle_color=None,
               language: str = "he") -> str:
    """OCR segment frames and return a majority-supported reading only."""
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    sampled_frame_count = len(image_paths)

    client = _get_openai_client()
    readings = [
        ocr_openai_single(
            p, client, model, subtitle_color=subtitle_color, language=language
        )
        for p in image_paths
    ]
    readings = [r for r in readings if r]
    if not readings:
        return ""
    if len(readings) == 1:
        return readings[0] if sampled_frame_count == 1 else ""

    # Treat a one-off reading as an OCR failure, not a consensus.
    clusters = []  # list of [representative_text, count]
    for r in readings:
        placed = False
        for cluster in clusters:
            cluster_text = " ".join(cluster[0].split())
            reading_text = " ".join(r.split())
            if difflib.SequenceMatcher(
                None, cluster_text, reading_text
            ).ratio() >= 0.96:
                cluster[1] += 1
                if len(r) > len(cluster[0]):
                    cluster[0] = r
                placed = True
                break
        if not placed:
            clusters.append([r, 1])
    clusters.sort(key=lambda c: (c[1], len(c[0])), reverse=True)
    required_votes = sampled_frame_count // 2 + 1
    if clusters[0][1] < required_votes:
        return ""
    return clusters[0][0]


_FOREIGN_SCRIPT_RE = None
_LETTER_REPEAT_RE = None
_HEBREW_WORD_RE = None
_ENGLISH_WORD_RE = None


def _has_selected_language(text: str, language: str) -> bool:
    hebrew_count = sum("\u05D0" <= char <= "\u05EA" for char in text)
    latin_count = sum(("A" <= char <= "Z") or ("a" <= char <= "z") for char in text)
    if language == "he":
        return hebrew_count > latin_count
    return latin_count > hebrew_count


def _is_plausible_ocr_correction(original: str, corrected: str,
                                  min_word_similarity: float = 0.7,
                                  min_replaced_word_char_similarity: float = 0.5,
                                  max_inserted_or_deleted_words: int = 1) -> bool:
    """True only if `corrected` looks like a genuine character-level OCR
    fix of `original`, not a reworded/synonym-swapped/retranslated/
    reordered version.

    A single short sentence can have exactly one of a handful of words
    "replaced" by either a real OCR letter-confusion fix OR a synonym
    substitution - a plain word-count-based similarity ratio can't tell
    these apart (e.g. 1-of-4 words different scores the same either way).
    The distinguishing signal is at the character level: an OCR
    letter-confusion fix only ever swaps a visually similar letter, so the
    replacement word's spelling stays close to the original misread word's
    spelling; a synonym/rewording substitutes a completely different word
    with little character overlap. So every word-level "replace" block
    additionally has its own character-level similarity checked.

    Reordered/rephrased clauses (e.g. moving a parenthetical, inserting an
    extra word like "said") don't show up as "replace" blocks at all -
    difflib represents a block that moved to a different position as a
    separate "delete" (from its old spot) plus "insert" (at its new spot),
    with a good overall ratio despite being a real rewrite. So this also
    caps the total number of whole words inserted/deleted (as opposed to
    simply replaced in place) - a real OCR fix essentially never needs to
    insert or delete whole words, only swap a misread letter within one.
    A Hebrew ו/! confusion is also accepted when normalizing ! to ו makes
    the complete lines identical.
    """
    if original != corrected and original.replace("!", "ו") == corrected.replace("!", "ו"):
        return True

    a_words = original.split()
    b_words = corrected.split()
    if not a_words or not b_words:
        return False
    sm = difflib.SequenceMatcher(None, a_words, b_words)
    if sm.ratio() < min_word_similarity:
        return False
    inserted_or_deleted = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            inserted_or_deleted += (j2 - j1)
        elif tag == "delete":
            inserted_or_deleted += (i2 - i1)
        if tag != "replace":
            continue
        orig_chunk = " ".join(a_words[i1:i2])
        corr_chunk = " ".join(b_words[j1:j2])
        char_sim = difflib.SequenceMatcher(None, orig_chunk, corr_chunk).ratio()
        if char_sim < min_replaced_word_char_similarity:
            return False
    if inserted_or_deleted > max_inserted_or_deleted_words:
        return False
    return True


def _has_foreign_script(text: str) -> bool:
    """True if text contains a character from a script outside Hebrew,
    Latin, digits, or common punctuation/whitespace. The multilingual
    correction model can drift into Arabic, Devanagari, Cyrillic, etc.;
    this guard rejects those scripts regardless of the selected language."""
    global _FOREIGN_SCRIPT_RE
    if _FOREIGN_SCRIPT_RE is None:
        import re
        _FOREIGN_SCRIPT_RE = re.compile(
            r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"  # Arabic
            r"\u0900-\u097F"  # Devanagari (Hindi)
            r"\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF"  # Bengali/Gurmukhi/Gujarati/Oriya/Tamil
            r"\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F"  # Telugu/Kannada/Malayalam
            r"\u0400-\u04FF\u0370-\u03FF\u0E00-\u0E7F"  # Cyrillic/Greek/Thai
            r"\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"  # CJK/Hangul
        )
    return bool(_FOREIGN_SCRIPT_RE.search(text))


_OLLAMA_USAGE_REPORTED = False


def _ollama_chat(host: str, model: str, prompt: str, temperature: float = 0.0, timeout: float = 120.0) -> str:
    """Minimal client for a local Ollama server's /api/chat endpoint (no
    extra pip dependency - stdlib urllib is enough for one POST call)."""
    import json
    import urllib.request

    global _OLLAMA_USAGE_REPORTED
    if not _OLLAMA_USAGE_REPORTED:
        marker = os.environ.get("ZIMBO_OLLAMA_USAGE_MARKER")
        if marker:
            with open(marker, "a", encoding="utf-8"):
                pass
        _OLLAMA_USAGE_REPORTED = True
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}) or {}).get("content", "").strip()


def _has_implausible_letter_repetition(text: str) -> bool:
    """True if any single Hebrew letter repeats 3+ times in a row within a
    word. Standard Hebrew orthography allows at most a doubled consonant
    letter (e.g. a doubled vav/yod used as a vowel), never a tripled one -
    a run of 3+ identical letters essentially only happens when an OCR
    engine misreads a cluster of similar-looking strokes (e.g. several
    thin vertical strokes) as repeats of the same letter. This is a fast,
    zero-LLM-call, deterministic red flag for severely garbled OCR output,
    independent of (and much more reliable than) asking the LLM itself
    whether a line "reads as coherent Hebrew" - on real-world garbled
    examples the LLM's own holistic judgment was fooled by otherwise
    sentence-like structure/punctuation, even though individual "words"
    like a tripled-vav run are not real Hebrew."""
    global _LETTER_REPEAT_RE
    if _LETTER_REPEAT_RE is None:
        import re
        _LETTER_REPEAT_RE = re.compile(r"([\u05D0-\u05EA])\1{2,}")
    return bool(_LETTER_REPEAT_RE.search(text))


def glossary_words(glossary: str, language: str = "he") -> set:
    """Split glossary contents into words for the selected language."""
    global _HEBREW_WORD_RE, _ENGLISH_WORD_RE
    if language == "he" and _HEBREW_WORD_RE is None:
        import re
        _HEBREW_WORD_RE = re.compile(r"[\u05D0-\u05EA]{2,}")
    if language == "en" and _ENGLISH_WORD_RE is None:
        import re
        _ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{2,}")
    word_re = _HEBREW_WORD_RE if language == "he" else _ENGLISH_WORD_RE
    words = set()
    for line in glossary.splitlines():
        words.update(word_re.findall(line))
    return words


def _hebrew_confusion_candidates(text: str, glossary_allowlist: set = None) -> list:
    """Suggest Hebrew OCR alternatives for uncommon words and final ו."""
    import re

    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return []

    pairs = (("פ", "כ"), ("ר", "ה"))
    allowlist = glossary_allowlist or set()
    suggestions = []
    seen = set()
    for word in re.findall(r"[\u05D0-\u05EA]{3,}", text):
        if word in seen or word in allowlist:
            continue
        seen.add(word)
        source_score = zipf_frequency(word, "he")
        if word.endswith("ו"):
            without_vav = word[:-1]
            alternative_score = zipf_frequency(without_vav, "he")
            if (
                alternative_score >= 2.0
                and alternative_score - source_score >= 1.5
            ):
                suggestions.append((word, without_vav + "!"))
        if source_score > 2.0:
            continue
        variants = set()
        for index, char in enumerate(word):
            for left, right in pairs:
                if char == left:
                    variants.add(word[:index] + right + word[index + 1:])
                elif char == right:
                    variants.add(word[:index] + left + word[index + 1:])
        ranked = sorted(
            ((zipf_frequency(variant, "he"), variant) for variant in variants),
            reverse=True,
        )
        if not ranked:
            continue
        best_score, best_variant = ranked[0]
        tied = len(ranked) > 1 and ranked[1][0] >= best_score - 0.1
        if not tied and best_score >= 1.5 and best_score - source_score >= 1.5:
            suggestions.append((word, best_variant))
    return suggestions[:6]


def _has_too_many_nonwords(text: str, glossary_allowlist: set = None,
                            min_word_len: int = 3, min_words: int = 2,
                            language: str = "he",
                            zipf_thresh: float = 1.0, frac_thresh: float = 0.5) -> bool:
    """True if most words don't look real in the selected language.
    Needs at least `min_words` words of `min_word_len`+ letters to
    even evaluate (a one- or two-word line is too small a sample - a
    single invented character name would trivially score 100% "unknown").
    Words from the optional glossary file are excluded. In Hebrew, two
    adjacent dictionary-unknown words or two unseen words are also a strong
    OCR-noise signal."""
    global _HEBREW_WORD_RE, _ENGLISH_WORD_RE
    if language == "he" and _HEBREW_WORD_RE is None:
        import re
        _HEBREW_WORD_RE = re.compile(r"[\u05D0-\u05EA]{2,}")
    if language == "en" and _ENGLISH_WORD_RE is None:
        import re
        _ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{2,}")
    word_re = _HEBREW_WORD_RE if language == "he" else _ENGLISH_WORD_RE
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return False
    allowlist = glossary_allowlist or set()
    words = [w for w in word_re.findall(text)
             if len(w) >= min_word_len and w not in allowlist]
    if len(words) < min_words:
        return False
    frequencies = [zipf_frequency(word, language) for word in words]
    bad = sum(1 for frequency in frequencies if frequency <= zipf_thresh)
    has_adjacent_unknown_words = (
        language == "he"
        and any(
            frequencies[i] <= zipf_thresh and frequencies[i + 1] <= zipf_thresh
            for i in range(len(frequencies) - 1)
        )
    )
    has_multiple_unseen_words = (
        language == "he"
        and sum(frequency == 0 for frequency in frequencies) >= 2
    )
    return (
        has_adjacent_unknown_words
        or has_multiple_unseen_words
        or (bad / len(words)) > frac_thresh
    )


def _has_degenerate_repetition(text: str, min_phrase_words: int = 1,
                                max_phrase_words: int = 4, min_repeats: int = 3,
                                min_repeats_single_word: int = 5) -> bool:
    """True if the same short word-sequence repeats min_repeats+ times in a
    row (e.g. "the sent of the sent of the sent of..."). This is a
    distinct failure mode from a one-off character misread: it's a
    vision/OCR model stuck in a decoding loop, producing a block of
    meaningless repeated tokens instead of recognizing it can't read the
    frame. Language-agnostic (works on both Hebrew and stray English
    hallucination loops), since it only looks at word-sequence repetition,
    not word content.
    A single word repeated 3x ("why? why? why?" / "never, never, never,")
    is completely normal spoken-dialogue emphasis, so that case alone
    needs a much higher bar (min_repeats_single_word) before being treated
    as suspicious - real degenerate decoding loops run for many more
    repeats than any dramatic emphasis would, while a repeated multi-word
    phrase (2+ words) is a much stronger, rarer signal that's kept at the
    lower min_repeats threshold."""
    words = text.split()
    n = len(words)
    for phrase_len in range(min_phrase_words, max_phrase_words + 1):
        needed = min_repeats_single_word if phrase_len == 1 else min_repeats
        if n < phrase_len * needed:
            continue
        i = 0
        while i + phrase_len * needed <= n:
            phrase = words[i:i + phrase_len]
            repeats = 1
            j = i + phrase_len
            while j + phrase_len <= n and words[j:j + phrase_len] == phrase:
                repeats += 1
                j += phrase_len
            if repeats >= needed:
                return True
            i += 1
    return False


def _looks_garbled(text: str, glossary_allowlist: set = None,
                    language: str = "he") -> bool:
    """Combined fast, deterministic (no LLM call) check for OCR output
    that's unlikely to be real, readable text: a Hebrew-specific repeated
    letter pattern, too many nonwords in the selected language, or a
    degenerate repeated-phrase loop in any script."""
    return (
        _has_implausible_letter_repetition(text)
        or _has_too_many_nonwords(
            text, glossary_allowlist=glossary_allowlist, language=language
        )
        or _has_degenerate_repetition(text)
    )


def _is_garbled_text(text: str, model: str, host: str, language: str) -> bool:
    """Ask the LLM a much simpler yes/no question than "fix this": does
    this text read as real, coherent selected-language text, or does it
    look like scrambled OCR noise? Used as a last-resort, best-effort check only
    when a proposed character-level correction was already rejected as
    untrustworthy and the fast letter-repetition heuristic didn't already
    catch it - note this holistic judgment call is not fully reliable (a
    small local model can be fooled by otherwise sentence-shaped garbled
    text), so it supplements but doesn't replace
    _has_implausible_letter_repetition. Defaults to "not garbled" (i.e.
    leaves the line unmarked) on any ambiguous or failed response, since
    this is a secondary safety net, not the primary correction path."""
    language_name = "Hebrew" if language == "he" else "English"
    prompt = (
        f"Does the following text read as real, coherent {language_name} - "
        "a sentence or phrase an actual person could have written or said, "
        "even if informal or slightly odd - or does it look like "
        "scrambled/garbled nonsense from a bad OCR scan? Respond with "
        "exactly one word: COHERENT or GARBLED.\n\n"
        f"Text: {text}\n"
    )
    try:
        verdict = _ollama_chat(host, model, prompt)
    except Exception:
        return False
    return "garbled" in verdict.strip().lower()


def llm_correct_text(text, prev_text, next_text, model: str, host: str,
                     glossary: str = "", language: str = "he") -> str:
    """Ask a local Ollama LLM to fix likely OCR errors in one subtitle line,
    using the surrounding lines as context so
    it can pick the linguistically plausible reading rather than a purely
    visual one. Lines without the selected language are left untouched,
    and any suspicious/garbled model output falls back to the
    original OCR text unchanged so this pass can only ever help, never
    silently corrupt a line. Severely garbled OCR input (see
    _looks_garbled) is caught earlier upstream in ocr_with_review (which
    flags and skips it before it ever reaches this function), since a
    model asked to make minimal edits to total nonsense tends to tweak a
    letter or two and return something that still passes the fidelity
    checks below while remaining just as unreadable - i.e. this function's
    accept/reject guard can only catch "the proposed fix diverged too much
    from the input", not "the input itself was garbage"."""
    if not text or not _has_selected_language(text, language):
        return text

    language_name = "Hebrew" if language == "he" else "English"
    glossary_block = (
        f"Known correct spellings that may appear (character names, show-"
        f"specific terms) - prefer these exact spellings whenever the OCR "
        f"text looks like a misread of one of them:\n{glossary}\n\n"
        if glossary else ""
    )
    confusion_guidance = ""
    if language == "he":
        allowlist = glossary_words(glossary, language="he")
        candidates = _hebrew_confusion_candidates(text, allowlist)
        candidate_text = "; ".join(
            f"{word} -> {candidate}" for word, candidate in candidates
        )
        confusion_guidance = (
            "Common Hebrew OCR confusions in this subtitle font include "
            "פ/כ and ר/ה in either direction, and an exclamation mark "
            "misread as a final ו (vav). Check punctuation carefully in "
            "short exclamations, but never replace ו globally. Consider "
            "these dictionary-based "
            "candidates only when grammar and neighboring dialogue confirm them; "
            "never apply blanket substitutions.\n"
            + (
                f"Possible word readings: {candidate_text}\n\n"
                if candidate_text else "\n"
            )
        )
    prompt = (
        f"You are proofreading noisy OCR output from {language_name} "
        "burned-in video subtitles. Fix only clear character-level "
        f"misreads in {language_name}; do not translate, paraphrase, or "
        "rewrite. Keep plausible words unchanged. The previous and next "
        "lines are read-only context: never include, quote, or correct "
        "them in your response. If no clear character-level misread is "
        "present, return the current line unchanged. Output only the "
        "corrected current line as plain subtitle text, preserving its "
        "line breaks and punctuation; do not output labels, explanations, "
        "or context. If the current line is too garbled to repair "
        f"confidently, return exactly: {OCR_REVIEW_MARKER}. Use the selected "
        "language's script; do not switch languages or scripts.\n\n"
        f"{confusion_guidance}"
        f"{glossary_block}"
        "Read-only previous-line context:\n"
        f"<previous>{prev_text or '(none)'}</previous>\n"
        "Current subtitle line to correct and return, without these tags:\n"
        f"<current>{text}</current>\n"
        "Read-only next-line context:\n"
        f"<next>{next_text or '(none)'}</next>\n"
    )
    try:
        corrected = _ollama_chat(host, model, prompt)
    except Exception as e:
        print(f"\n  [warn] LLM correction call failed ({e!r}); keeping original OCR text.", flush=True)
        return text

    if corrected == OCR_REVIEW_MARKER:
        return OCR_REVIEW_MARKER

    original_line = text.rstrip()
    if (
        original_line
        and original_line[-1].isalnum()
        and corrected.endswith((".", "!", "?", "…", ",", ";", ":"))
        and original_line.replace("!", "ו") != corrected.replace("!", "ו")
    ):
        corrected = corrected.rstrip(".,!?…;:")

    # Defensive validation: a small quantized model can occasionally emit
    # garbled/empty output, drift into a different script entirely
    # (Arabic/Hindi/etc.) despite the prompt, or collapse a multi-line
    # caption's line breaks into one long line. It can also - despite being
    # explicitly told not to - rephrase/retranslate/synonym-swap the line
    # into different (but similar-length, same-script) wording instead of
    # doing a literal character-level fix; a pure length-ratio check
    # doesn't catch that, so _is_plausible_ocr_correction additionally
    # requires most of the original words to survive unchanged/in order,
    # AND requires any changed word to still be character-similar to what
    # it replaced (a real letter-confusion fix tweaks a letter or two; a
    # synonym swap doesn't share the original word's spelling at all).
    # Only accept the model's output if it looks like a sane, same-script,
    # same-structure, similarly-sized, mostly-verbatim correction.
    if (
        not corrected
        or "\ufffd" in corrected
        or not _has_selected_language(corrected, language)
        or _has_foreign_script(corrected)
        or corrected.count("\n") != text.count("\n")
        or not (0.4 * len(text) <= len(corrected) <= 2.0 * len(text))
        or not _is_plausible_ocr_correction(text, corrected)
    ):
        # The model's proposed fix was rejected. All of _looks_garbled's
        # checks (implausible letter repetition, too many non-dictionary
        # words, degenerate repetition) already ran upstream in
        # ocr_with_review before this text was ever handed to the LLM
        # pass, but rejection can still mean one of two things: (a) the
        # original OCR text was already fine as typed, or (b) the OCR text
        # is garbled in a subtler way none of those heuristics cover. Ask
        # the LLM's best-effort (imperfect - it can be fooled by otherwise
        # sentence-shaped garbled text) coherence judgment to try to tell
        # them apart before falling back to the original text unmarked.
        if _is_garbled_text(text, model, host, language):
            return OCR_REVIEW_MARKER
        return text
    return corrected


def llm_correct_entries(entries, model: str, host: str, output_path: str,
                        glossary: str = "", language: str = "he",
                        review_callback=None, subtitle_color=None,
                        output_format: str = "srt", checkpoint_callback=None):
    """Post-process a full list of (start, end, text) subtitle entries with
    a local LLM correction pass, one call per entry using neighboring
    entries as context. Checkpoints the selected subtitle format after
    every entry like the OCR loop does, so an interruption never loses
    already-corrected work."""
    corrected_entries = []
    total = len(entries)
    t0 = time.time()
    for idx, entry in enumerate(entries, start=1):
        t_start, t_end, text = entry[0], entry[1], entry[2]
        rest = entry[3:]
        prev_text = entries[idx - 2][2] if idx >= 2 else None
        next_text = entries[idx][2] if idx < total else None
        # Flagged "needs manual review" lines are skipped outright (never
        # sent to the LLM - there's nothing sane to "correct" in OCR noise
        # that already drifted to the wrong script), and are not used as
        # neighboring context for adjacent lines either, so their garbled
        # text can't leak into a sibling caption's correction prompt.
        if prev_text and prev_text.startswith(OCR_REVIEW_MARKER):
            prev_text = None
        if next_text and next_text.startswith(OCR_REVIEW_MARKER):
            next_text = None
        if text.startswith(OCR_REVIEW_MARKER):
            corrected = text
        else:
            corrected = llm_correct_text(
                text, prev_text, next_text, model, host,
                glossary=glossary, language=language,
            )
            frame_path = rest[0] if rest else None
            if (
                corrected == OCR_REVIEW_MARKER
                and review_callback is not None
                and frame_path
            ):
                corrected = _review_ocr_text(
                    Segment(0, 0, frame_path), text, review_callback,
                    subtitle_color=subtitle_color,
                )
        corrected_entries.append((t_start, t_end, corrected) + rest)

        elapsed = time.time() - t0
        avg = elapsed / idx
        remaining = avg * (total - idx)
        print(
            f"[LLM correct {idx}/{total}] {idx / total * 100:5.1f}% | "
            f"elapsed {_fmt_duration(elapsed)} | avg {avg:.1f}s/line | "
            f"ETA {_fmt_duration(remaining)}",
            flush=True,
        )
        write_subtitles(output_path, corrected_entries + entries[idx:], output_format)
        if checkpoint_callback:
            checkpoint_callback()
    return corrected_entries


def ocr(seg: "Segment", engine: str = "tesseract", openai_model: str = "gpt-4o",
        subtitle_color=None, language: str = "he", surya_recognition_batch_size: int | None = None,
        surya_consensus_selector=None) -> str:
    if engine == "openai":
        frames = seg.consensus_frame_paths or [seg.mid_frame_path]
        return ocr_openai(
            frames, model=openai_model, subtitle_color=subtitle_color,
            language=language,
        )
    if engine == "surya":
        frames = seg.consensus_frame_paths or [seg.mid_frame_path]
        return ocr_surya(frames, subtitle_color=subtitle_color,
                         recognition_batch_size=surya_recognition_batch_size,
                         consensus_selector=surya_consensus_selector)
    return ocr_tesseract(
        seg.mid_frame_path, subtitle_color=subtitle_color, language=language
    )




def _ocr_tesseract_high_confidence(image_path: str, subtitle_color=None,
                                   language: str = "he", min_confidence: float = 50,
                                   require_all_words: bool = False) -> str:
    """Retry a difficult crop with bright-stroke isolation and word confidence."""
    import csv
    import io
    import tempfile

    with Image.open(image_path) as source:
        if subtitle_color is None:
            image = ImageOps.autocontrast(source.convert("L"))
            image = image.point(lambda pixel: 255 if pixel > 210 else 0)
        else:
            image = Image.fromarray(binarize(source, subtitle_color=subtitle_color))
    image = image.resize(
        (image.width * 4, image.height * 4), Image.NEAREST
    )

    tesseract_language = "heb" if language == "he" else "eng"
    with tempfile.TemporaryDirectory() as temp_dir:
        prep_path = os.path.join(temp_dir, "subtitle.png")
        image.save(prep_path)
        result = subprocess.run(
            [
                TESSERACT, prep_path, "stdout", "-l", tesseract_language,
                "--psm", "11", "tsv",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    lines = {}
    for row in csv.DictReader(io.StringIO(result.stdout), delimiter="\t"):
        word = row["text"].strip()
        if word:
            if float(row["conf"]) < min_confidence:
                if require_all_words:
                    return ""
                continue
            line_key = (row["block_num"], row["par_num"], row["line_num"])
            lines.setdefault(line_key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def _ocr_tesseract_frame_consensus(image_paths, language, glossary_allowlist):
    if len(image_paths) < 3:
        return ""
    votes = {}
    for image_path in image_paths:
        candidate = _ocr_tesseract_high_confidence(
            image_path, language=language, min_confidence=70, require_all_words=True
        )
        if (
            candidate
            and _has_selected_language(candidate, language)
            and not _has_foreign_script(candidate)
            and not _looks_garbled(candidate, glossary_allowlist=glossary_allowlist, language=language)
        ):
            key = " ".join(candidate.split()).casefold()
            votes.setdefault(key, []).append(candidate)
    majority = len(image_paths) // 2 + 1
    for readings in votes.values():
        if len(readings) >= majority:
            return readings[0]
    return ""


def _ocr_tesseract_fallback(image_path: str, subtitle_color=None,
                            glossary_allowlist: set = None,
                            language: str = "he") -> str:
    """Return a fallback read only when two Tesseract modes agree."""
    standard_text = ocr_tesseract(
        image_path, subtitle_color=subtitle_color, language=language
    )
    high_confidence_text = _ocr_tesseract_high_confidence(
        image_path, subtitle_color=subtitle_color, language=language
    )

    def is_usable(candidate: str) -> bool:
        return bool(
            candidate
            and _has_selected_language(candidate, language)
            and not _has_foreign_script(candidate)
            and not _looks_garbled(
                candidate,
                glossary_allowlist=glossary_allowlist,
                language=language,
            )
        )

    if not is_usable(standard_text) or not is_usable(high_confidence_text):
        return ""

    def normalize(value: str) -> str:
        return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())

    if difflib.SequenceMatcher(
        None, normalize(standard_text), normalize(high_confidence_text)
    ).ratio() < 0.96:
        return ""
    return max((standard_text, high_confidence_text), key=len)


def _apply_verified_hebrew_confusions(text, image_paths, subtitle_color=None,
                                       glossary_allowlist: set = None) -> str:
    candidates = _hebrew_confusion_candidates(
        text, glossary_allowlist=glossary_allowlist
    )
    unresolved = dict(candidates)
    if not unresolved:
        return text

    for image_path in image_paths:
        try:
            retry = _ocr_tesseract_high_confidence(
                image_path, subtitle_color=subtitle_color, language="he"
            )
        except (OSError, subprocess.SubprocessError) as e:
            print(
                f"\n  [warn] Tesseract confusion check failed for "
                f"{image_path} ({e!r}).",
                flush=True,
            )
            continue

        for source, candidate in list(unresolved.items()):
            candidate_pattern = (
                rf"(?<![\u05D0-\u05EA]){re.escape(candidate)}"
                rf"(?![\u05D0-\u05EA])"
            )
            if not re.search(candidate_pattern, retry):
                continue
            source_pattern = (
                rf"(?<![\u05D0-\u05EA]){re.escape(source)}"
                rf"(?![\u05D0-\u05EA])"
            )
            text = re.sub(source_pattern, candidate, text, count=1)
            del unresolved[source]
            print(
                f"\n  [info] Tesseract confirmed Hebrew correction "
                f"{source} -> {candidate}.",
                flush=True,
            )
        if not unresolved:
            break
    return text


def _review_ocr_text(seg: Segment, candidate_text: str,
                     review_callback, subtitle_color=None) -> str:
    if review_callback is None:
        return OCR_REVIEW_MARKER
    reviewed = review_callback(seg, candidate_text, subtitle_color)
    if not isinstance(reviewed, str) or not reviewed.strip():
        return OCR_REVIEW_MARKER
    reviewed = reviewed.strip()
    return OCR_REVIEW_MARKER if reviewed == OCR_REVIEW_MARKER else reviewed


def _interactive_ocr_review(seg: Segment, candidate_text: str,
                            subtitle_color=None) -> str:
    import tkinter as tk
    from PIL import ImageDraw, ImageTk

    try:
        with Image.open(seg.mid_frame_path) as source:
            image = source.convert("RGB")
    except OSError as e:
        print(f"\n  [warn] cannot open OCR review frame ({e!r}).", flush=True)
        return OCR_REVIEW_MARKER

    text_bounds = Image.fromarray(
        binarize(image, subtitle_color=subtitle_color)
    ).getbbox()
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        text_bounds or (0, 0, image.width - 1, image.height - 1),
        outline=(255, 0, 0),
        width=2,
    )
    image = image.resize((image.width * 2, image.height * 2), Image.NEAREST)
    image.thumbnail((1100, 360), Image.NEAREST)

    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"\n  [warn] cannot open OCR review window ({e!r}).", flush=True)
        return OCR_REVIEW_MARKER

    root.title("Review OCR caption")
    root.resizable(False, False)
    tk.Label(
        root,
        text="Red outline marks the detected caption area. Confirm or edit the text; Esc skips.",
    ).pack(padx=10, pady=(10, 4))
    try:
        photo = ImageTk.PhotoImage(image)
    except tk.TclError as e:
        root.destroy()
        print(f"\n  [warn] cannot display OCR review frame ({e!r}).", flush=True)
        return OCR_REVIEW_MARKER
    image_label = tk.Label(root, image=photo)
    image_label.image = photo
    image_label.pack(padx=10, pady=4)

    editor = tk.Text(root, width=90, height=4, wrap="word")
    editor.tag_configure("rtl", justify="right")
    if candidate_text and not candidate_text.startswith(OCR_REVIEW_MARKER):
        editor.insert("1.0", candidate_text)
        editor.tag_add("rtl", "1.0", "end")
    editor.pack(padx=10, pady=4)

    status = tk.Label(root, text="")
    status.pack(padx=10, pady=(0, 4))
    result = [OCR_REVIEW_MARKER]

    def accept():
        reviewed = editor.get("1.0", "end-1c").strip()
        if not reviewed:
            status.config(text="Enter a caption or choose Skip.")
            return
        result[0] = reviewed
        root.destroy()

    def skip():
        root.destroy()

    buttons = tk.Frame(root)
    buttons.pack(pady=(0, 10))
    tk.Button(buttons, text="Confirm / save", command=accept).pack(
        side="left", padx=4
    )
    tk.Button(buttons, text="Skip", command=skip).pack(side="left", padx=4)
    root.bind("<Control-Return>", lambda event: accept())
    root.bind("<Escape>", lambda event: skip())
    root.protocol("WM_DELETE_WINDOW", skip)
    root.mainloop()
    return result[0]


def ocr_with_review(seg: "Segment", engine: str = "tesseract", openai_model: str = "gpt-4o",
                     glossary_allowlist: set | None = None, subtitle_color=None,
                     language: str = "he", review_callback=None,
                     surya_recognition_batch_size: int | None = None) -> str:
    """Retry untrusted OCR with Tesseract and mark unresolved segments.

    Empty results are treated as uncertain rather than silently dropping a
    detected subtitle segment from the output subtitle file.
    """
    language_name = "Hebrew" if language == "he" else "English"
    def is_usable(candidate: str) -> bool:
        return bool(
            candidate
            and _has_selected_language(candidate, language)
            and not _has_foreign_script(candidate)
            and not _looks_garbled(
                candidate,
                glossary_allowlist=glossary_allowlist,
                language=language,
            )
        )

    corrected_candidates = {}

    def correct_candidate(candidate):
        if candidate not in corrected_candidates:
            corrected_candidates[candidate] = (
                _apply_verified_hebrew_confusions(
                    candidate, seg.consensus_frame_paths or [seg.mid_frame_path],
                    subtitle_color=subtitle_color, glossary_allowlist=glossary_allowlist,
                )
                if language == "he" else candidate
            )
        return corrected_candidates[candidate]

    def select_consensus(readings):
        ranked = sorted(readings, key=lambda reading: reading[1], reverse=True)
        for candidate, _confidence in ranked:
            if is_usable(correct_candidate(candidate)):
                return candidate
        return ranked[0][0]

    text = ocr(
        seg, engine=engine, openai_model=openai_model,
        subtitle_color=subtitle_color, language=language,
        surya_recognition_batch_size=surya_recognition_batch_size,
        surya_consensus_selector=select_consensus if engine == "surya" else None,
    )
    if engine == "surya" and language == "he":
        text = correct_candidate(text)

    if is_usable(text):
        return text

    if engine != "tesseract":
        try:
            fallback_text = _ocr_tesseract_fallback(
                seg.mid_frame_path, subtitle_color=subtitle_color,
                glossary_allowlist=glossary_allowlist,
                language=language,
            )
        except Exception as e:
            print(f"\n  [warn] Tesseract fallback OCR failed ({e!r}).", flush=True)
            fallback_text = ""
        if is_usable(fallback_text):
            print(
                f"\n  [info] recovered a readable {language_name} line "
                "via Tesseract fallback.",
                flush=True,
            )
            return fallback_text

    if not text:
        reason = "returned no text"
    elif _has_foreign_script(text):
        reason = "returned text in a foreign script"
    elif not _has_selected_language(text, language):
        reason = f"returned no {language_name} text"
    else:
        reason = "looks garbled"
    print(
        f"\n  [warn] OCR {reason}; recovery or review is needed.",
        flush=True,
    )
    return _review_ocr_text(
        seg, text, review_callback, subtitle_color=subtitle_color
    )


class OCRMemoryError(RuntimeError):
    pass


def _ocr_segment_with_retry(seg: Segment, idx: int, total: int, engine: str,
                            openai_model: str, glossary_allowlist: set | None,
                            subtitle_color, language: str,
                            review_callback=None, surya_recognition_batch_size: int | None = None,
                            uncertainty_callback=None) -> tuple[str, bool]:
    for attempt in range(2):
        try:
            text = ocr_with_review(
                seg, engine=engine, openai_model=openai_model,
                glossary_allowlist=glossary_allowlist,
                subtitle_color=subtitle_color, language=language,
                review_callback=uncertainty_callback or review_callback,
                surya_recognition_batch_size=surya_recognition_batch_size,
            )
            return text if text.strip() else OCR_REVIEW_MARKER, False
        except Exception as e:
            gc.collect()
            if isinstance(e, MemoryError) or (
                isinstance(e, RuntimeError)
                and ("out of memory" in str(e).lower() or "not enough memory" in str(e).lower())
            ):
                raise OCRMemoryError(
                    f"OCR ran out of memory at segment {idx}/{total}. "
                    "The previous subtitle checkpoint is preserved; free memory and resume."
                ) from e
            if attempt == 0:
                print(
                    f"\n  [warn] segment {idx}/{total} failed ({e!r}); "
                    "retrying once ...",
                    flush=True,
                )
            else:
                print(
                    f"\n  [warn] segment {idx}/{total} failed again "
                    f"({e!r}); marking it for review.",
                    flush=True,
                )
    return _review_ocr_text(
        seg, "", review_callback, subtitle_color=subtitle_color
    ), True


def _edge_crop_review_callback(video, start, end, crop, consensus_frames, engine,
                               openai_model, glossary_allowlist, language, review_callback,
                               surya_recognition_batch_size=None):
    if engine != "surya":
        return review_callback

    def review(seg, candidate_text, subtitle_color):
        expanded_crop = None
        try:
            paths = seg.consensus_frame_paths or [seg.mid_frame_path]
            edge_clipped = False
            for path in paths:
                with Image.open(path) as image:
                    mask = binarize(image, subtitle_color=subtitle_color)
                if np.count_nonzero(mask[-5:]) >= 8:
                    edge_clipped = True
                    break
            if edge_clipped and crop is not None:
                x, y, width, height = crop
                _video_width, video_height = get_video_resolution(video)
                padding = max(16, min(64, round(height * 0.3)))
                expanded_height = min(video_height - y, height + padding)
                if expanded_height > height:
                    expanded_crop = (x, y, width, expanded_height)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"  [warn] Could not retry with a taller crop: {exc}", flush=True)

        if expanded_crop:
            from reocr_flagged import extract_consensus_frames

            print("  [info] Retrying uncertain OCR with a taller subtitle crop.", flush=True)
            with tempfile.TemporaryDirectory(prefix="zimbo-crop-retry-") as temp_dir:
                try:
                    frames = extract_consensus_frames(
                        video, start, end, expanded_crop,
                        temp_dir, 0, max(3, consensus_frames),
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(f"  [warn] Could not extract frames for the crop retry: {exc}", flush=True)
                    frames = []
                if len(frames) >= 3:
                    retry_segment = Segment(0, len(frames) - 1, frames[len(frames) // 2], frames)
                    result = ocr_with_review(
                        retry_segment, engine=engine, openai_model=openai_model,
                        glossary_allowlist=glossary_allowlist, subtitle_color=subtitle_color,
                        language=language, surya_recognition_batch_size=surya_recognition_batch_size,
                    )
                    if result and not result.startswith(OCR_REVIEW_MARKER):
                        print("  [info] Recovered the caption with the taller crop.", flush=True)
                        return result
                else:
                    print("  [warn] Crop retry could not extract three frames.", flush=True)
        return _review_ocr_text(seg, candidate_text, review_callback, subtitle_color=subtitle_color)

    return review


def frame_to_time(frame_idx, fps, start_offset):
    return start_offset + frame_idx / fps


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


@contextmanager
def _atomic_subtitle_writer(path, encoding, newline=None):
    path = os.path.abspath(path)
    fd, temp_path = tempfile.mkstemp(prefix=".zimbo-subtitle-", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as stream:
            yield stream
        for attempt in range(6):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                if attempt == 5:
                    raise PermissionError(
                        f"Could not update {path}; the subtitle may be open in another "
                        "application or access is denied. Close it and resume processing."
                    ) from exc
                if attempt == 0:
                    print(f"Subtitle file is temporarily unavailable; retrying: {path}", flush=True)
                time.sleep(1)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def write_srt(path, entries):
    with _atomic_subtitle_writer(path, "utf-8") as f:
        for i, entry in enumerate(entries, start=1):
            t_start, t_end, text = entry[0], entry[1], entry[2]
            f.write(f"{i}\n{fmt_ts(t_start)} --> {fmt_ts(t_end)}\n{text}\n\n")


def _fmt_ass_ts(seconds):
    centiseconds = max(0, int(round(seconds * 100)))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"


def write_ass(path, entries):
    with _atomic_subtitle_writer(path, "utf-8-sig", newline="\r\n") as f:
        f.write(ASS_HEADER)
        for entry in entries:
            t_start, t_end, text = entry[0], entry[1], entry[2]
            ass_text = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
            f.write(
                f"Dialogue: 0,{_fmt_ass_ts(t_start)},{_fmt_ass_ts(t_end)},"
                f"Default,,0,0,0,,{ass_text}\n"
            )


def read_ass(path):
    entries = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.startswith("Dialogue:"):
                continue
            parts = line.rstrip("\r\n")[len("Dialogue:"):].split(",", 9)
            if len(parts) != 10:
                raise ValueError(f"Invalid ASS Dialogue line {line_number}.")
            try:
                start = _parse_ass_timestamp(parts[1].strip())
                end = _parse_ass_timestamp(parts[2].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid ASS Dialogue line {line_number}: {exc}") from exc
            text = (
                parts[9].replace(r"\N", "\n")
                .replace(r"\n", "\n")
                .replace(r"\h", " ")
                .replace("\u200f", "")
                .replace("\u202b", "")
                .replace("\u202c", "")
            )
            text = re.sub(r"\{[^}]*\}", "", text)
            if not text.strip():
                raise ValueError(f"Missing subtitle text on ASS Dialogue line {line_number}.")
            entries.append((start, end, text))
    return entries


def _parse_ass_timestamp(timestamp):
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})\.(\d{2})", timestamp)
    if not match:
        raise ValueError(f"invalid timestamp {timestamp!r}")
    hours, minutes, seconds, centiseconds = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds + centiseconds / 100


def write_subtitles(path, entries, output_format="srt"):
    if output_format == "ass":
        write_ass(path, entries)
    elif output_format == "srt":
        write_srt(path, entries)
    else:
        raise ValueError(f"Unsupported subtitle format: {output_format}")


def emit_range_checkpoint(path):
    directory = os.path.dirname(os.path.abspath(path))
    fd, checkpoint = tempfile.mkstemp(prefix="checkpoint-", suffix=os.path.splitext(path)[1], dir=directory)
    os.close(fd)
    try:
        shutil.copyfile(path, checkpoint)
    except OSError:
        os.unlink(checkpoint)
        raise
    print(f"ZIMBO_RANGE_CHECKPOINT {os.path.basename(checkpoint)}", flush=True)


def read_srt(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        contents = f.read().strip()
    if not contents:
        return []

    entries = []
    for block_number, block in enumerate(
        re.split(r"\r?\n\s*\r?\n", contents), start=1
    ):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ValueError(f"Invalid SRT block {block_number}.")
        timestamps = lines[1].split(" --> ")
        if len(timestamps) != 2:
            raise ValueError(f"Invalid timestamp range in SRT block {block_number}.")
        try:
            start = _parse_srt_timestamp(timestamps[0])
            end = _parse_srt_timestamp(timestamps[1])
        except ValueError as e:
            raise ValueError(f"Invalid SRT block {block_number}: {e}") from e
        text = "\n".join(lines[2:])
        if not text:
            raise ValueError(f"Missing subtitle text in SRT block {block_number}.")
        entries.append((start, end, text))
    return entries


def read_subtitles(path, subtitle_format="srt"):
    if subtitle_format == "ass":
        return read_ass(path)
    if subtitle_format == "srt":
        return read_srt(path)
    raise ValueError(f"Unsupported subtitle format: {subtitle_format}")


def _parse_srt_timestamp(timestamp):
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2}),(\d{3})", timestamp)
    if not match:
        raise ValueError(f"invalid timestamp {timestamp!r}")
    hours, minutes, seconds, milliseconds = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def _resume_segment_index(entries, segments, fps, start_offset):
    if not entries:
        return 0
    last_start = entries[-1][0]
    matches = [
        index
        for index, segment in enumerate(segments)
        if abs(frame_to_time(segment.start_frame, fps, start_offset) - last_start) < 0.001
    ]
    if len(matches) != 1:
        raise ValueError(
            "Cannot safely resume: the final SRT timestamp does not uniquely "
            "match a detected segment start."
        )
    return matches[0] + 1


class SelectedCueUncertain(RuntimeError):
    pass


def reprocess_single_cue(args, crop, subtitle_color, glossary, glossary_allowlist, review_callback):
    from reocr_flagged import extract_consensus_frames

    path = args.output_srt
    with open(path, "rb") as stream:
        original_hash = hashlib.sha256(stream.read()).hexdigest()
    if original_hash != args.expected_sha256:
        raise ValueError("Generated subtitle changed since the cue was selected; reload and try again.")
    document = read_document(path)
    if not 1 <= args.cue_index <= len(document["entries"]):
        raise ValueError("Selected caption no longer exists.")
    index = args.cue_index - 1
    cue = document["entries"][index]
    start = timestamp_to_seconds(cue["start"])
    end = timestamp_to_seconds(cue["end"])
    if abs(start - args.cue_start) > 0.001 or abs(end - args.cue_end) > 0.001:
        raise ValueError("Selected caption timing changed; reload and try again.")
    with tempfile.TemporaryDirectory(prefix="zimbo-cue-") as temp_dir:
        frames = extract_consensus_frames(
            args.video, start, end, crop, temp_dir, args.cue_index,
            args.consensus_frames if args.engine != "tesseract" else 1,
        )
        if not frames:
            raise SelectedCueUncertain("Could not extract any frames for the selected caption.")
        segment = Segment(0, len(frames) - 1, frames[len(frames) // 2], frames)
        print(f"Processing caption {args.cue_index}: {cue['start']} --> {cue['end']}", flush=True)
        cue_review = _edge_crop_review_callback(
            args.video, start, end, crop, args.consensus_frames, args.engine,
            args.openai_model, glossary_allowlist, args.language, review_callback,
            surya_recognition_batch_size=1,
        )
        text, failed = _ocr_segment_with_retry(
            segment, 1, 1, args.engine, args.openai_model, glossary_allowlist,
            subtitle_color, args.language, review_callback=review_callback,
            surya_recognition_batch_size=1, uncertainty_callback=cue_review,
        )
        if not failed and args.engine == "surya" and text.startswith(OCR_REVIEW_MARKER):
            try:
                retry = _ocr_tesseract_frame_consensus(frames, args.language, glossary_allowlist)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"  [warn] Tesseract frame-consensus retry failed: {exc}", flush=True)
                retry = ""
            if retry:
                print("  [info] recovered the selected caption with Tesseract frame consensus.", flush=True)
                text = retry
        if args.llm_correct and not text.startswith(OCR_REVIEW_MARKER):
            previous = document["entries"][index - 1]["text"] if index else None
            following = document["entries"][index + 1]["text"] if index + 1 < len(document["entries"]) else None
            previous = None if previous and previous.startswith(OCR_REVIEW_MARKER) else previous
            following = None if following and following.startswith(OCR_REVIEW_MARKER) else following
            text = llm_correct_text(text, previous, following, args.llm_model, args.llm_host,
                                    glossary=glossary, language=args.language)
        if args.reocr_flagged and text.startswith(OCR_REVIEW_MARKER):
            candidate = ocr_openai(frames, model=args.openai_model, subtitle_color=subtitle_color,
                                   language=args.language)
            if candidate and _has_selected_language(candidate, args.language) and not _looks_garbled(candidate, language=args.language):
                text = candidate
                failed = False
        if failed or not text.strip() or text.startswith(OCR_REVIEW_MARKER):
            raise SelectedCueUncertain("The selected caption is still uncertain; the generated file was not changed.")
        entries = [dict(entry, _source_index=i) for i, entry in enumerate(document["entries"])]
        entries[index]["text"] = text
        saved = write_staged_document(document, path, entries, expected_sha256=original_hash)
        if args.metadata_dir:
            try:
                write_caption_crop_mapping(
                    args.metadata_dir, path, args.video,
                    [(start, end, text, segment.mid_frame_path, args.cue_index)],
                )
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Generated subtitle was updated, but crop metadata failed: {exc}") from exc
        print(f"Updated generated caption {args.cue_index}. My Subtitle was not changed.", flush=True)
        return saved["_written_sha256"]


def reprocess_selected_cues(args, selection, crop, subtitle_color, glossary, glossary_allowlist, review_callback):
    target = args.output_srt
    with open(target, "rb") as stream:
        original_hash = hashlib.sha256(stream.read()).hexdigest()
    if original_hash != args.expected_sha256:
        raise ValueError("Generated subtitle changed since the captions were selected; reload and try again.")
    document = read_document(target)
    seen = set()
    for cue in selection:
        index, start, end = cue
        if index in seen or not 1 <= index <= len(document["entries"]):
            raise ValueError("Selected caption indices are invalid or duplicated.")
        entry = document["entries"][index - 1]
        if abs(timestamp_to_seconds(entry["start"]) - start) > 0.001 or abs(timestamp_to_seconds(entry["end"]) - end) > 0.001:
            raise ValueError(f"Selected caption {index} timing changed; reload and try again.")
        seen.add(index)
    failed = []
    updated = 0
    for position, (index, start, end) in enumerate(selection):
        args.cue_index, args.cue_start, args.cue_end = index, start, end
        try:
            args.expected_sha256 = reprocess_single_cue(
                args, crop, subtitle_color, glossary, glossary_allowlist, review_callback,
            )
            updated += 1
        except (SelectedCueUncertain, SubtitleInlineFormattingError) as exc:
            failed.append(index)
            print(f"Caption {index} was not changed: {exc}", flush=True)
        except OCRMemoryError:
            with open(target, "rb") as stream:
                if hashlib.sha256(stream.read()).hexdigest() != args.expected_sha256:
                    raise ValueError("Generated subtitle changed during OCR; reload before retrying.")
            failed.extend(cue[0] for cue in selection[position:])
            print(
                f"Caption {index} ran out of memory. Stopping; free memory before retrying "
                "the unchanged captions.",
                flush=True,
            )
            break
    print(f"Updated {updated} selected caption(s); {len(failed)} could not be processed. My Subtitle was not changed.", flush=True)
    if failed:
        print("Unchanged captions: " + ", ".join(map(str, failed)), flush=True)
        raise SystemExit(1)


def save_training_manifest(training_data_dir, video_basename, entries):
    """Persist a durable copy of this run's representative OCR frames plus
    a manifest.jsonl under <training_data_dir>/<video_basename>/, pairing
    each kept subtitle entry with its frame image and the text that was in
    the .srt when this run finished.

    This is deliberately just "Phase 1" data collection: the text snapshot
    here is only a convenience default. If you later hand-correct the
    .srt, build_training_dataset.py re-reads the live .srt (matching back
    to these images by entry index) instead of trusting this frozen copy,
    so manual corrections are never lost or overridden.
    """
    video_dir = os.path.join(training_data_dir, video_basename)
    images_dir = os.path.join(video_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    manifest_path = os.path.join(video_dir, "manifest.jsonl")
    kept = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for i, entry in enumerate(entries, start=1):
            t_start, t_end, text = entry[0], entry[1], entry[2]
            frame_path = entry[3] if len(entry) > 3 else None
            if not frame_path or not os.path.isfile(frame_path):
                continue
            image_name = f"seg_{i:05d}.png"
            try:
                shutil.copyfile(frame_path, os.path.join(images_dir, image_name))
            except OSError as e:
                print(f"  [warn] could not copy training frame for entry {i} ({e!r}); skipping it.")
                continue
            mf.write(json.dumps({
                "index": i,
                "file_name": os.path.join("images", image_name).replace("\\", "/"),
                "start": t_start,
                "end": t_end,
                "text": text,
            }, ensure_ascii=False) + "\n")
            kept += 1
    print(f"Saved {kept} training-data frame(s)/entries to {video_dir}")


def fmt_ts(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("output_srt")
    ap.add_argument(
        "--output-format", choices=["srt", "ass"], default=None,
        help="Subtitle format (defaults to the output filename extension, or SRT).",
    )
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--cue-index", type=int, default=None)
    ap.add_argument("--cue-start", type=float, default=None)
    ap.add_argument("--cue-end", type=float, default=None)
    ap.add_argument("--cue-selection", default=None)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--reocr-flagged", action="store_true")
    ap.add_argument(
        "--crop", default=None,
        help="Subtitle crop box as 'x,y,w,h' in source-video pixel "
             "coordinates. Overrides the hard-coded default. Use "
             "select_crop.py to pick this interactively from a video frame.",
    )
    ap.add_argument(
        "--subtitle-color", default=None,
        help="Optional sampled subtitle fill color as 'R,G,B' (0-255). "
             "Helps isolate colored text during OCR preprocessing.",
    )
    ap.add_argument(
        "--language", choices=["he", "en"], default="he",
        help="Subtitle language to recognize and retain: Hebrew (he) or English (en).",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="Resume an interrupted run by loading the existing SRT and "
             "continuing after its last subtitle timestamp.",
    )
    ap.add_argument(
        "--engine", choices=["tesseract", "openai", "surya"], default="tesseract",
        help="OCR engine. 'openai' requires your own OPENAI_API_KEY env var "
             "and bills calls to your OpenAI account. 'surya' runs fully "
             "locally/offline (no API key, no per-call cost) using the Surya "
             "OCR models, at the cost of slower CPU inference. Both are "
             "generally more accurate on stylized subtitle fonts than local "
             "Tesseract.",
    )
    ap.add_argument(
        "--openai-model", default="gpt-4o",
        help="OpenAI vision-capable model to use when --engine openai is selected.",
    )
    ap.add_argument(
        "--limit-segments", type=int, default=None,
        help="Only OCR the first N detected segments. Useful for cheaply "
             "testing OCR quality/cost (especially with --engine openai) "
             "before committing to a full run.",
    )
    ap.add_argument(
        "--consensus-frames", type=int, default=3,
        help="Number of distinct frames per segment to OCR and vote across "
             "when using --engine openai/surya. 1 disables multi-frame "
             "voting (fastest, one OCR call per segment); higher values are "
             "more robust to a single blurry/compressed frame but "
             "proportionally slower/costlier. Ignored for --engine tesseract.",
    )
    ap.add_argument(
        "--interactive-review", action="store_true",
        help="When OCR is uncertain or fails, open a frame review window "
             "with the detected caption area outlined so you can confirm, "
             "correct, or skip the text.",
    )
    ap.add_argument(
        "--llm-correct", action="store_true",
        help="After OCR, run a local LLM correction pass over the finished "
             "subtitle entries via a local Ollama server, using each line's "
             "neighbors as context to fix likely OCR letter-confusion "
             "errors in the selected language. Fully local/offline - "
             "requires Ollama "
             "running with --llm-model pulled (e.g. 'ollama pull "
             "aya-expanse:8b'). Unrepairable OCR is flagged for review.",
    )
    ap.add_argument(
        "--llm-model", default="aya-expanse:8b",
        help="Ollama model to use for --llm-correct. Must be multilingual "
             "with good support for the selected subtitle language "
             "(default: aya-expanse:8b).",
    )
    ap.add_argument(
        "--llm-host", default="http://localhost:11434",
        help="Base URL of the local Ollama server for --llm-correct.",
    )
    ap.add_argument(
        "--glossary", default=None,
        help="Path to a plain-text file, one term per line, of known-"
             "correct spellings (character names, show-specific slang, "
             "recurring phrases) to bias --llm-correct toward. This is how "
             "you 'teach' the correction pass about a specific show: add "
             "any name/word it keeps misreading to this file and it will "
             "be given to the model as context on every line.",
    )
    ap.add_argument(
        "--training-data-dir", default=None,
        help="If set, persist a copy of each kept subtitle entry's "
             "representative OCR frame plus a manifest.jsonl (under "
             "<dir>/<video-basename>/) mapping each entry to its frame "
             "and the text that was in the selected subtitle file when "
             "this run finished. "
             "This is Phase 1 of building a local fine-tuning dataset for "
             "Surya: after optionally hand-correcting the resulting subtitle, "
             "use build_training_dataset.py to consolidate everything "
             "(across however many videos you've processed this way) into "
             "one combined dataset, automatically skipping any line still "
             "flagged with the OCR-uncertain marker.",
    )
    ap.add_argument(
        "--metadata-dir", default=None,
        help="If set, save each kept subtitle cue's representative cropped "
             "OCR frame and a cue mapping under this project metadata folder.",
    )
    ap.add_argument(
        "--result-manifest", default=None,
        help="Write the final cue timings and OCR frame paths to a JSON file.",
    )
    ap.add_argument("--notify-checkpoints", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.output_format is None:
        extension = os.path.splitext(args.output_srt)[1].lower().lstrip(".")
        args.output_format = extension if extension in {"srt", "ass"} else "srt"
    review_callback = (
        _interactive_ocr_review if args.interactive_review else None
    )

    resume_entries = []
    if args.resume:
        if not os.path.isfile(args.output_srt):
            ap.error("--resume requires an existing output subtitle file.")
        try:
            resume_entries = read_subtitles(args.output_srt, args.output_format)
        except ValueError as e:
            ap.error(f"Cannot resume from {args.output_srt}: {e}")
        if not resume_entries:
            ap.error("--resume requires a subtitle file with at least one entry.")

    glossary = ""
    if args.glossary:
        with open(args.glossary, "r", encoding="utf-8") as f:
            glossary = "\n".join(ln.strip() for ln in f if ln.strip())
    glossary_allowlist = glossary_words(glossary, language=args.language)

    subtitle_color = None
    if args.subtitle_color:
        try:
            subtitle_color = tuple(int(value) for value in args.subtitle_color.split(","))
        except ValueError:
            ap.error("--subtitle-color must be 'R,G,B', e.g. 255,240,40")
        if len(subtitle_color) != 3 or any(value < 0 or value > 255 for value in subtitle_color):
            ap.error("--subtitle-color must contain three integers from 0 to 255")

    if args.crop:
        try:
            x, y, w, h = (int(v) for v in args.crop.split(","))
        except ValueError:
            ap.error("--crop must be 'x,y,w,h' (four integers), e.g. 260,760,1400,300")
        crop = (x, y, w, h)
    else:
        crop = CROP

    if args.cue_index is not None or args.cue_selection is not None:
        stem = os.path.splitext(os.path.basename(args.output_srt))[0].casefold()
        if stem.endswith(("_my", "_fixed")):
            ap.error("Selected-caption processing cannot write a personal subtitle.")
        if args.cue_selection is not None:
            if args.cue_index is not None or not args.expected_sha256:
                ap.error("Selected captions require a file hash and cannot be combined with --cue-index.")
            try:
                import math
                values = json.loads(args.cue_selection)
                if not isinstance(values, list) or not values:
                    raise ValueError("Select at least one caption.")
                selection = []
                for value in values:
                    if not isinstance(value, list) or len(value) != 3 or type(value[0]) is not int:
                        raise ValueError("Each selected caption needs an index, start and end.")
                    index = value[0]
                    start, end = float(value[1]), float(value[2])
                    if index < 1 or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                        raise ValueError("Selected captions must have valid indices and timings.")
                    selection.append((index, start, end))
            except (TypeError, ValueError) as exc:
                ap.error(f"Invalid selected captions: {exc}")
            if args.reocr_flagged and not os.environ.get("OPENAI_API_KEY"):
                ap.error("OPENAI_API_KEY is required for the selected GPT-4o re-OCR option.")
            reprocess_selected_cues(args, selection, crop, subtitle_color, glossary, glossary_allowlist, review_callback)
            return
        if args.cue_start is None or args.cue_end is None or not args.expected_sha256:
            ap.error("Selected-caption processing requires the original timing and file hash.")
        if args.cue_start < 0 or args.cue_end <= args.cue_start:
            ap.error("Selected caption has invalid timing.")
        if args.reocr_flagged and not os.environ.get("OPENAI_API_KEY"):
            ap.error("OPENAI_API_KEY is required for the selected GPT-4o re-OCR option.")
        reprocess_single_cue(args, crop, subtitle_color, glossary, glossary_allowlist, review_callback)
        return

    # Keep extracted frames separate per video so a multi-video batch that
    # shares one output folder never overwrites another video's frames.
    video_basename = os.path.splitext(os.path.basename(args.video))[0]
    frames_dir = os.path.join(
        os.path.dirname(os.path.abspath(args.output_srt)), f"_frames_tmp_{video_basename}"
    )
    print(f"OCR language: {args.language}")
    print(f"Extracting frames @ {args.fps}fps from t={args.start}s for {args.duration}s ...")
    extract_frames(args.video, frames_dir, args.start, args.duration, args.fps, crop=crop)

    print("Detecting subtitle segments ...")
    segments = find_segments(frames_dir, args.fps, consensus_frames=args.consensus_frames)
    print(f"Found {len(segments)} candidate subtitle segments.")

    if args.limit_segments is not None:
        segments = segments[: args.limit_segments]
        print(f"Limiting OCR to first {len(segments)} segment(s).")

    try:
        resume_index = _resume_segment_index(
            resume_entries, segments, args.fps, args.start
        )
    except ValueError as e:
        ap.error(str(e))
    if args.resume:
        print(
            f"Resuming after segment {resume_index}/{len(segments)}; "
            f"keeping {len(resume_entries)} existing entries."
        )

    entries = list(resume_entries)
    total = len(segments)
    failed = 0
    t0 = time.time()
    for idx, seg in enumerate(
        segments[resume_index:], start=resume_index + 1
    ):
        t_start = frame_to_time(seg.start_frame, args.fps, args.start)
        t_end = frame_to_time(seg.end_frame + 1, args.fps, args.start)
        segment_review = _edge_crop_review_callback(
            args.video, t_start, t_end, crop, args.consensus_frames, args.engine,
            args.openai_model, glossary_allowlist, args.language, review_callback,
        )
        text, segment_failed = _ocr_segment_with_retry(
            seg, idx, total, args.engine, args.openai_model,
            glossary_allowlist, subtitle_color, args.language,
            review_callback=review_callback, uncertainty_callback=segment_review,
        )
        failed += int(segment_failed)
        review_frames = seg.consensus_frame_paths or [seg.mid_frame_path]
        print(
            f"\n[review {idx}/{total}] {fmt_ts(t_start)} --> {fmt_ts(t_end)}\n"
            f"frames: {', '.join(review_frames)}\n"
            f"OCR: {text!r}",
            flush=True,
        )
        if text:
            # seg.mid_frame_path is always set regardless of engine/
            # consensus voting, so it's used consistently as "the" image
            # representing this entry if/when training data is collected.
            entries.append((t_start, t_end, text, seg.mid_frame_path))

        elapsed = time.time() - t0
        processed_this_run = idx - resume_index
        avg = elapsed / processed_this_run
        remaining = avg * (total - idx)
        pct = idx / total * 100
        # Checkpoint after every segment so a crash/interruption never loses
        # already-completed work in the selected subtitle format.
        write_subtitles(args.output_srt, entries, args.output_format)
        if args.notify_checkpoints:
            emit_range_checkpoint(args.output_srt)
        print(
            f"[{idx}/{total}] {pct:5.1f}% | elapsed {_fmt_duration(elapsed)} "
            f"| avg {avg:.1f}s/seg | ETA {_fmt_duration(remaining)} "
            f"| kept {len(entries)} entries"
            + (f" | failed {failed}" if failed else ""),
            flush=True,
        )

    print(f"Done OCR-ing all {total} segments in {_fmt_duration(time.time() - t0)}.")
    if failed:
        print(
            f"{failed} segment(s) failed OCR even after a retry."
        )

    entries = merge_duplicate_entries(entries)
    print(f"After merging near-duplicates: {len(entries)} entries.")

    write_subtitles(args.output_srt, entries, args.output_format)
    if args.notify_checkpoints:
        emit_range_checkpoint(args.output_srt)
    print(f"Wrote {len(entries)} subtitle entries to {args.output_srt}")

    if args.llm_correct:
        print(f"Running local LLM correction pass ({args.llm_model} via {args.llm_host}) ...")
        entries = llm_correct_entries(
            entries, args.llm_model, args.llm_host, args.output_srt,
            glossary=glossary, language=args.language,
            review_callback=review_callback, subtitle_color=subtitle_color,
            output_format=args.output_format,
            checkpoint_callback=(lambda: emit_range_checkpoint(args.output_srt)) if args.notify_checkpoints else None,
        )
        write_subtitles(args.output_srt, entries, args.output_format)
        print(f"LLM correction pass done. Wrote {len(entries)} subtitle entries to {args.output_srt}")

    if args.training_data_dir:
        save_training_manifest(args.training_data_dir, video_basename, entries)

    if args.metadata_dir:
        mapping_path = write_caption_crop_mapping(
            args.metadata_dir,
            args.output_srt,
            args.video,
            entries,
        )
        print(f"Saved subtitle-to-crop mapping to {mapping_path}")
    if args.result_manifest:
        with open(args.result_manifest, "w", encoding="utf-8") as manifest:
            json.dump(
                [{"index": index, "start": entry[0], "end": entry[1], "frame": entry[3]}
                 for index, entry in enumerate(entries, start=1) if len(entry) > 3 and entry[3]],
                manifest,
                ensure_ascii=False,
            )

if __name__ == "__main__":
    main()
