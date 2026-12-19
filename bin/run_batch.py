"""Run subtitle extraction for a batch of videos."""

import argparse
import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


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


def run_logged(command: list[str], log_file: Path, append: bool = False) -> int:
    with log_file.open("a" if append else "w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()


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
    print(f"Found {len(videos)} video file(s) to consider.", flush=True)
    processed = skipped_existing = skipped_crop = failed = 0
    for index, video in enumerate(videos, 1):
        print(f"\n======================================================\n[{index}/{len(videos)}] {video.name}\n======================================================", flush=True)
        output_dir = video.parent if args.OutputNextToVideo else output
        existing = versioned_outputs(output_dir, video.stem, args.OutputFormat)
        legacy = output_dir / f"{video.stem}.{args.OutputFormat}"
        has_output = bool(existing) or legacy.is_file()
        resuming = (args.Resume or video.name in resume_names) and has_output
        if resuming:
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
        command = [args.PythonExe, "-u", str(ROOT / "extract_subs.py"), str(video), str(subtitle),
                   "--start", "0", "--duration", str(duration), "--fps", str(args.Fps),
                   "--crop", crop, "--engine", args.Engine, "--language", args.Language,
                   "--consensus-frames", str(args.ConsensusFrames), "--output-format", args.OutputFormat]
        if args.Engine == "openai":
            command += ["--openai-model", args.OpenAiModel]
        if color:
            command += ["--subtitle-color", color]
        if args.LimitSegments > 0 and not resuming:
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
        if args.MetadataFolder:
            command += ["--metadata-dir", str(args.MetadataFolder)]
        print(f"Duration: {duration}s | Engine: {args.Engine} | Language: {args.Language} | Crop: {crop}\nOutput: {subtitle}", flush=True)
        code = run_logged(command, logs / f"{video.stem}.log")
        if code:
            print(f"Extraction failed (exit code {code}).", flush=True)
            failed += 1
            continue
        print("Extraction completed.", flush=True)
        processed += 1
        if args.ReocrFlagged:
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
