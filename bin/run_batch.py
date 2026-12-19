"""Run subtitle extraction for a batch of videos."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from caption_metadata import write_caption_crop_mapping
from subtitle_editor_io import read_document, timestamp_to_seconds, write_staged_document


ROOT = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".mpg", ".mpeg"}


def contain_child_processes() -> None:
    if os.name != "nt":
        return
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("ProcessUserTimeLimit", ctypes.c_longlong), ("JobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())


def versioned_outputs(folder: Path, basename: str, fmt: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(basename)}_v(\d+)\.{re.escape(fmt)}$", re.I)
    if not folder.is_dir():
        return []
    matches = [(int(match.group(1)), path) for path in folder.iterdir()
               if path.is_file() and (match := pattern.match(path.name))]
    return [path for _, path in sorted(matches, key=lambda item: item[0])]


def pipe_names(value: str) -> list[str]:
    if not (value.startswith("|") and value.endswith("|")):
        raise ValueError("Video names must be a pipe-framed list.")
    return [name for name in value.split("|") if name]


def run_logged(command: list[str], log_file: Path, append: bool = False, checkpoint_callback=None) -> int:
    with log_file.open("a" if append else "w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                if checkpoint_callback is not None and line.startswith("ZIMBO_RANGE_CHECKPOINT "):
                    try:
                        checkpoint_callback(line.strip().split(" ", 1)[1])
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        message = f"Extraction failed while saving a checkpoint: {exc}\n"
                        print(message, end="", flush=True)
                        log.write(message)
                        log.flush()
                        process.terminate()
                        process.wait()
                        return 1
                    continue
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()


def subtitle_snapshot(path: Path, expected_hash: str):
    if not path.is_file():
        if expected_hash != "missing":
            raise ValueError("Generated subtitle was removed; refresh and try again.")
        return None, None
    with path.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    if digest != expected_hash:
        raise ValueError("Generated subtitle changed; refresh and try again.")
    document = read_document(path)
    with path.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != digest:
            raise ValueError("Generated subtitle changed while loading; try again.")
    return document, digest


def reprocess_boundary(document, position: float) -> float:
    if document is None:
        return position
    containing = [
        timestamp_to_seconds(entry["start"])
        for entry in document["entries"]
        if timestamp_to_seconds(entry["start"]) < position < timestamp_to_seconds(entry["end"])
    ]
    return min(containing, default=position)


def commit_reprocessed_range(target: Path, document, expected_hash, staged: Path, boundary: float, partial=False):
    new_document = read_document(staged)
    if not new_document["entries"]:
        raise ValueError("No captions were detected; the generated subtitle was not changed.")
    if document is None:
        entries = [dict(entry, _source_index=index) for index, entry in enumerate(new_document["entries"])]
        saved = write_staged_document(new_document, target, entries, expected_sha256=expected_hash)
        return 0, saved["_written_sha256"]
    prefix = [
        dict(entry, _source_index=index)
        for index, entry in enumerate(document["entries"])
        if timestamp_to_seconds(entry["end"]) <= boundary
    ]
    new_entries = [dict(entry, _source_index=None) for entry in new_document["entries"]]
    suffix = []
    if partial:
        processed_until = max(timestamp_to_seconds(entry["end"]) for entry in new_entries)
        suffix = [
            dict(entry, _source_index=index)
            for index, entry in enumerate(document["entries"])
            if timestamp_to_seconds(entry["end"]) > max(boundary, processed_until)
        ]
    saved = write_staged_document(document, target, prefix + new_entries + suffix, expected_sha256=expected_hash)
    return len(prefix), saved["_written_sha256"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-VideosFolder", required=True, type=Path)
    for name in ("CropsFolder", "OutputFolder", "LogsFolder", "MetadataFolder", "TrainingDataDir", "Glossary"):
        parser.add_argument("-" + name, type=Path)
    for name in ("OutputNextToVideo", "Overwrite", "Resume", "InteractiveReview", "LlmCorrect", "ReocrFlagged"):
        parser.add_argument("-" + name, action="store_true")
    parser.add_argument("-OutputFormat", choices=("srt", "ass"), default="srt")
    parser.add_argument("-VideoNames", default="")
    parser.add_argument("-ResumeVideoNames", default="")
    parser.add_argument("-Engine", choices=("tesseract", "surya", "openai"), default="surya")
    parser.add_argument("-Language", choices=("he", "en"), default="he")
    parser.add_argument("-OpenAiModel", default="gpt-4o")
    parser.add_argument("-ConsensusFrames", type=int, default=3)
    parser.add_argument("-Fps", type=float, default=5)
    parser.add_argument("-LimitSegments", type=int, default=0)
    parser.add_argument("-LlmModel", default="aya-expanse:8b")
    parser.add_argument("-LlmHost", default="http://localhost:11434")
    parser.add_argument("-PythonExe", default=sys.executable)
    parser.add_argument("-StartAt", type=float)
    parser.add_argument("-CueIndex", type=int)
    parser.add_argument("-CueStart", type=float)
    parser.add_argument("-CueEnd", type=float)
    parser.add_argument("-CueSelection")
    parser.add_argument("-TargetSubtitle", type=Path)
    parser.add_argument("-ExpectedHash")
    args = parser.parse_args(argv)
    if not args.VideosFolder.is_dir():
        parser.error(f"Videos folder not found: {args.VideosFolder}")
    if args.Resume and (args.Overwrite or args.LimitSegments > 0):
        parser.error("-Resume cannot be combined with -Overwrite or -LimitSegments.")
    try:
        resume_names = set(pipe_names(args.ResumeVideoNames)) if args.ResumeVideoNames else set()
        names = (pipe_names(args.VideoNames) if args.VideoNames.startswith("|")
                 else [name for name in args.VideoNames.split(";") if name])
    except ValueError as exc:
        parser.error(str(exc))
    base = args.VideosFolder.parent
    crops = args.CropsFolder or base / "crops"
    output = args.OutputFolder or base / "subtitles"
    logs = args.LogsFolder or base / "logs"
    for directory in (crops, logs, *(() if args.OutputNextToVideo else (output,))):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MODEL_CACHE_DIR", str(ROOT / "models"))
    if args.ReocrFlagged and not os.environ.get("OPENAI_API_KEY"):
        if args.StartAt is not None or args.CueIndex is not None or args.CueSelection is not None:
            parser.error("OPENAI_API_KEY is required for the selected GPT-4o re-OCR option.")
        print("Warning: OPENAI_API_KEY is not set; skipping GPT-4o re-OCR.", flush=True)
        args.ReocrFlagged = False
    if names:
        videos = []
        for name in names:
            video = args.VideosFolder / name
            if video.is_file():
                videos.append(video)
            else:
                print(f"Warning: Video not found, skipping: {video}", flush=True)
    else:
        videos = sorted((p for p in args.VideosFolder.iterdir()
                         if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
                        key=lambda p: p.name.casefold())
    if not videos:
        print("No video files to process.")
        return 0
    targeted = args.StartAt is not None or args.CueIndex is not None or args.CueSelection is not None
    if targeted:
        if (len(videos) != 1 or sum(value is not None for value in (args.StartAt, args.CueIndex, args.CueSelection)) != 1
                or args.TargetSubtitle is None or not args.ExpectedHash):
            parser.error("Targeted processing requires one video, one mode, a subtitle path and its hash.")
        if args.StartAt is not None and (not math.isfinite(args.StartAt) or args.StartAt < 0):
            parser.error("Start position must be a non-negative finite number.")
        if args.CueIndex is not None and (
            args.CueIndex < 1 or args.CueStart is None or args.CueEnd is None
            or not math.isfinite(args.CueStart) or not math.isfinite(args.CueEnd)
            or args.CueStart < 0 or args.CueEnd <= args.CueStart
        ):
            parser.error("Selected caption needs a valid index and timing.")
        if args.TrainingDataDir:
            parser.error("Training-data collection is not supported during targeted reprocessing.")
    print(f"Found {len(videos)} video file(s) to consider.", flush=True)
    processed = skipped_existing = skipped_crop = failed = 0
    for index, video in enumerate(videos, 1):
        print(f"\n======================================================\n[{index}/{len(videos)}] {video.name}\n======================================================", flush=True)
        output_dir = video.parent if args.OutputNextToVideo else output
        existing = versioned_outputs(output_dir, video.stem, args.OutputFormat)
        legacy = output_dir / f"{video.stem}.{args.OutputFormat}"
        has_output = bool(existing) or legacy.is_file()
        resuming = (args.Resume or video.name in resume_names) and has_output
        if targeted:
            subtitle = args.TargetSubtitle
            allowed = re.fullmatch(
                rf"{re.escape(video.stem)}(?:_v\d+)?\.{re.escape(args.OutputFormat)}",
                subtitle.name, re.IGNORECASE,
            )
            if not allowed or subtitle.parent.resolve() != output_dir.resolve():
                parser.error("The target must be this video's generated subtitle in the selected output folder.")
            resuming = False
        elif resuming:
            subtitle = existing[-1] if existing else legacy
        elif has_output and not args.Overwrite:
            print(f"Subtitle already exists at '{existing[-1] if existing else legacy}'. Skipping.", flush=True)
            skipped_existing += 1
            continue
        else:
            next_version = int(re.search(r"_v(\d+)$", existing[-1].stem, re.I).group(1)) + 1 if existing else 1
            subtitle = output_dir / f"{video.stem}_v{next_version:03d}.{args.OutputFormat}"
        crop_file = crops / f"{video.stem}.txt"
        if not crop_file.is_file():
            print(f"No crop box found at '{crop_file}'. Skipping.", flush=True)
            skipped_crop += 1
            continue
        crop_lines = crop_file.read_text(encoding="utf-8-sig").splitlines()
        if not crop_lines:
            raise ValueError(f"Empty crop box file: {crop_file}")
        crop = crop_lines[0].strip()
        color = None
        for line in crop_lines[1:]:
            if line.startswith("color="):
                match = re.fullmatch(r"color=(\d+),(\d+),(\d+)", line)
                if not match or any(int(channel) > 255 for channel in match.groups()):
                    raise ValueError(f"Invalid sampled subtitle color in '{crop_file}'.")
                color = ",".join(match.groups())
        probe = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
                               capture_output=True, text=True)
        try:
            if probe.returncode:
                raise ValueError(probe.stderr.strip())
            duration = math.ceil(float(probe.stdout.strip()))
        except (ValueError, OverflowError):
            print(f"Failed to detect duration via ffprobe for '{video.name}'. Skipping.", flush=True)
            failed += 1
            continue
        if targeted:
            try:
                document, original_hash = subtitle_snapshot(subtitle, args.ExpectedHash)
                if (args.CueIndex is not None or args.CueSelection is not None) and document is None:
                    raise ValueError("No generated subtitle exists for the selected caption.")
                boundary = reprocess_boundary(document, args.StartAt) if args.StartAt is not None else None
                if boundary is not None and boundary >= duration:
                    raise ValueError("Player position is at or beyond the end of the video.")
            except (OSError, ValueError) as exc:
                print(f"Extraction failed: {exc}", flush=True)
                failed += 1
                continue
        else:
            boundary = None
        command = [args.PythonExe, "-u", str(ROOT / "extract_subs.py"), str(video), str(subtitle),
                   "--start", str(boundary if boundary is not None else 0),
                   "--duration", str(duration - boundary if boundary is not None else duration), "--fps", str(args.Fps),
                   "--crop", crop, "--engine", args.Engine, "--language", args.Language,
                   "--consensus-frames", str(args.ConsensusFrames), "--output-format", args.OutputFormat]
        if args.Engine == "openai":
            command += ["--openai-model", args.OpenAiModel]
        if color:
            command += ["--subtitle-color", color]
        if args.LimitSegments > 0 and not resuming and not targeted:
            command += ["--limit-segments", str(args.LimitSegments)]
        if resuming:
            command.append("--resume")
        if args.InteractiveReview:
            command.append("--interactive-review")
        if args.LlmCorrect:
            command += ["--llm-correct", "--llm-model", args.LlmModel, "--llm-host", args.LlmHost]
            if args.Glossary:
                command += ["--glossary", str(args.Glossary)]
        if args.TrainingDataDir:
            command += ["--training-data-dir", str(args.TrainingDataDir)]
        if args.MetadataFolder and boundary is None:
            command += ["--metadata-dir", str(args.MetadataFolder)]
        if args.CueIndex is not None:
            command += [
                "--cue-index", str(args.CueIndex), "--cue-start", str(args.CueStart),
                "--cue-end", str(args.CueEnd), "--expected-sha256", args.ExpectedHash,
            ]
            if args.ReocrFlagged:
                command.append("--reocr-flagged")
        if args.CueSelection is not None:
            command += ["--cue-selection", args.CueSelection, "--expected-sha256", args.ExpectedHash]
            if args.ReocrFlagged:
                command.append("--reocr-flagged")
        print(f"Duration: {duration}s | Engine: {args.Engine} | Language: {args.Language} | Crop: {crop}\nOutput: {subtitle}", flush=True)
        if boundary is not None:
            range_boundary: float = boundary
            with tempfile.TemporaryDirectory(prefix="zimbo-range-") as temp_dir:
                staged = Path(temp_dir) / f"processed.{args.OutputFormat}"
                manifest = Path(temp_dir) / "crops.json"
                command[4] = str(staged)
                command += ["--result-manifest", str(manifest), "--notify-checkpoints"]
                print(f"Reprocessing from {boundary:.2f}s; completed captions are saved as processing advances.", flush=True)
                expected_hash = original_hash

                def save_checkpoint(name):
                    nonlocal expected_hash
                    if Path(name).name != name or not name.startswith("checkpoint-") or not name.endswith(staged.suffix):
                        raise ValueError("Invalid range checkpoint filename.")
                    checkpoint = staged.parent / name
                    try:
                        if read_document(checkpoint)["entries"]:
                            _, expected_hash = commit_reprocessed_range(
                                subtitle, document, expected_hash, checkpoint, range_boundary, partial=True,
                            )
                            print("Saved completed range captions.", flush=True)
                    finally:
                        checkpoint.unlink(missing_ok=True)

                code = run_logged(command, logs / f"{video.stem}.log", append=True, checkpoint_callback=save_checkpoint)
                if not code and args.ReocrFlagged:
                    reocr = [args.PythonExe, "-u", str(ROOT / "reocr_flagged.py"), str(video), str(staged),
                             "--crop", crop, "--language", args.Language, "--openai-model", args.OpenAiModel,
                             "--consensus-frames", str(args.ConsensusFrames), "--notify-checkpoints"]
                    if color:
                        reocr += ["--subtitle-color", color]
                    code = run_logged(reocr, logs / f"{video.stem}.log", append=True, checkpoint_callback=save_checkpoint)
                if not code:
                    try:
                        crop_records = json.loads(manifest.read_text(encoding="utf-8")) if args.MetadataFolder else []
                        prefix_count, expected_hash = commit_reprocessed_range(
                            subtitle, document, expected_hash, staged, boundary,
                        )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        print(f"Extraction failed: {exc}", flush=True)
                        code = 1
                    if not code and args.MetadataFolder:
                        try:
                            mapping_entries = [
                                (cue["start"], cue["end"], "", cue["frame"], prefix_count + cue["index"])
                                for cue in crop_records
                            ]
                            write_caption_crop_mapping(args.MetadataFolder, subtitle, video, mapping_entries)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            print(f"Generated subtitle was updated, but crop metadata failed: {exc}", flush=True)
                            code = 1
        else:
            code = run_logged(command, logs / f"{video.stem}.log", append=resuming or targeted)
        if code:
            print(f"Extraction failed (exit code {code}).", flush=True)
            failed += 1
            continue
        print("Extraction completed.", flush=True)
        processed += 1
        if args.ReocrFlagged and not targeted:
            print("\nRe-OCR-ing [OCR UNCERTAIN] lines with GPT-4o ...", flush=True)
            command = [args.PythonExe, "-u", str(ROOT / "reocr_flagged.py"), str(video), str(subtitle),
                       "--crop", crop, "--language", args.Language, "--openai-model", args.OpenAiModel,
                       "--consensus-frames", str(args.ConsensusFrames)]
            if color:
                command += ["--subtitle-color", color]
            code = run_logged(command, logs / f"{video.stem}.log", append=True)
            if code:
                print(f"GPT-4o re-OCR pass failed (exit code {code}) - flagged lines kept as-is.", flush=True)
    print(f"\n===== Batch finished =====\nProcessed:            {processed}\nSkipped (had output): {skipped_existing}\nSkipped (no crop):    {skipped_crop}\nFailed:               {failed}", flush=True)
    return int(bool(failed or skipped_crop))


if __name__ == "__main__":
    contain_child_processes()
    raise SystemExit(main())
