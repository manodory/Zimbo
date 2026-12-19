<#
.SYNOPSIS
    Batch-runs extract_subs.py (burned-in subtitle OCR extraction) over a
    folder of videos, using per-video crop boxes already picked with
    select_crop.py / Gui.ps1.

.DESCRIPTION
    For every requested video under -VideosFolder:
      1. Looks up its crop box from "<CropsFolder>\<basename>.txt" (written
         by select_crop.py). Videos without a crop file are skipped with a
         warning - pick a crop for them first (Gui.ps1's "Pick Crop" button,
         or `python select_crop.py <video> --out <CropsFolder>\<basename>.txt`).
      2. Auto-detects the video's duration via ffprobe.
      3. Skips videos that already have a versioned output subtitle under
         -OutputFolder, unless -Overwrite is set (which creates a new version).
      4. Runs extract_subs.py with the chosen engine/options, teeing its
         live output to both the console and a per-video log file under
         -LogsFolder.
      5. If -ReocrFlagged is set and the run produced a subtitle file, re-OCRs
         just that video's "[OCR UNCERTAIN]"-flagged lines with GPT-4o
         vision (reocr_flagged.py), appending its output to the same log.

.PARAMETER VideoNames
    Optional semicolon-separated list of specific video file names (as they
    appear under -VideosFolder) to process. The GUI uses a pipe-framed list
    instead, since semicolons are valid in Windows file names. If omitted,
    every supported video file found directly under -VideosFolder is considered.

.PARAMETER Language
    Language to recognize and retain: "he" (Hebrew, default) or "en" (English).

.PARAMETER OutputNextToVideo
    Write each versioned subtitle next to its source video file (in
    -VideosFolder) instead of under -OutputFolder. Takes precedence over
    -OutputFolder when both are given.

.PARAMETER OutputFormat
    Subtitle output format: srt or ass.

.PARAMETER ReocrFlagged
    After a successful extraction, re-OCR just the lines already flagged
    "[OCR UNCERTAIN - please review/retype this line]" using GPT-4o
    vision (reocr_flagged.py), reusing -OpenAiModel/-ConsensusFrames.
    Requires OPENAI_API_KEY to be set in the environment.

.PARAMETER TrainingDataDir
    If set, passed through to extract_subs.py's --training-data-dir for
    every video processed in this batch: persists each kept subtitle
    entry's representative OCR frame plus a manifest under
    "<TrainingDataDir>\<video-basename>\", for later use with
    build_training_dataset.py to build a local Surya fine-tuning dataset.

.PARAMETER MetadataFolder
    If set, passed through to extract_subs.py to save representative OCR
    crop images and subtitle cue mappings in the project's metadata folder.

.PARAMETER InteractiveReview
    Open a frame review window for uncertain OCR lines.
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$VideosFolder,

    [string]$CropsFolder,
    [string]$OutputFolder,
    [string]$LogsFolder,
    [string]$MetadataFolder,
    [switch]$OutputNextToVideo,
    [string]$TrainingDataDir,
    [ValidateSet("srt", "ass")]
    [string]$OutputFormat = "srt",

    [string]$VideoNames,

    [ValidateSet("tesseract", "surya", "openai")]
    [string]$Engine = "surya",
    [ValidateSet("he", "en")]
    [string]$Language = "he",
    [string]$OpenAiModel = "gpt-4o",
    [int]$ConsensusFrames = 3,
    [double]$Fps = 5,
    [int]$LimitSegments = 0,
    [switch]$Overwrite,
    [switch]$InteractiveReview,

    [switch]$LlmCorrect,
    [string]$LlmModel = "aya-expanse:8b",
    [string]$LlmHost = "http://localhost:11434",
    [string]$Glossary,

    [switch]$ReocrFlagged,

    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$ScriptRoot = $PSScriptRoot
if (-not $env:MODEL_CACHE_DIR) {
    $env:MODEL_CACHE_DIR = Join-Path $ScriptRoot "models"
}
$EngineScript = Join-Path $ScriptRoot "extract_subs.py"
$ReocrScript = Join-Path $ScriptRoot "reocr_flagged.py"

function Get-VersionedOutputs {
    param([string]$Folder, [string]$BaseName, [string]$Format)
    if (-not (Test-Path -LiteralPath $Folder)) { return @() }
    $basePattern = [regex]::Escape($BaseName)
    $extension = [regex]::Escape($Format)
    return @(
        Get-ChildItem -LiteralPath $Folder -File |
            Where-Object { $_.Name -match "^${basePattern}_v\d+\.${extension}$" } |
            Sort-Object { [int]([regex]::Match($_.BaseName, '_v(\d+)$').Groups[1].Value) }
    )
}

function Get-NextVersionedOutput {
    param([string]$Folder, [string]$BaseName, [string]$Format)
    $existing = @(Get-VersionedOutputs -Folder $Folder -BaseName $BaseName -Format $Format)
    $nextVersion = 1
    if ($existing.Count -gt 0) {
        $latest = [regex]::Match($existing[-1].BaseName, '_v(\d+)$')
        $nextVersion = [int]$latest.Groups[1].Value + 1
    }
    $version = "{0:D3}" -f $nextVersion
    return Join-Path $Folder "${BaseName}_v${version}.${Format}"
}

if (-not (Test-Path $VideosFolder)) {
    Write-Error "Videos folder not found: $VideosFolder"
    exit 1
}
if (-not $CropsFolder) { $CropsFolder = Join-Path (Split-Path $VideosFolder -Parent) "crops" }
if (-not $OutputFolder) { $OutputFolder = Join-Path (Split-Path $VideosFolder -Parent) "subtitles" }
if (-not $LogsFolder) { $LogsFolder = Join-Path (Split-Path $VideosFolder -Parent) "logs" }

if ($ReocrFlagged -and -not $env:OPENAI_API_KEY) {
    Write-Warning "ReocrFlagged was requested but OPENAI_API_KEY is not set - skipping the GPT-4o re-OCR pass for this whole batch."
    $ReocrFlagged = $false
}

New-Item -ItemType Directory -Path $CropsFolder -Force | Out-Null
if (-not $OutputNextToVideo) { New-Item -ItemType Directory -Path $OutputFolder -Force | Out-Null }
New-Item -ItemType Directory -Path $LogsFolder -Force | Out-Null

$videoExtensions = ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".mpg", ".mpeg"

if ($VideoNames) {
    if ($VideoNames.StartsWith("|") -and $VideoNames.EndsWith("|")) {
        $names = $VideoNames -split "\|" | Where-Object { $_ }
    }
    else {
        $names = $VideoNames -split ";" | Where-Object { $_ }
    }
    $videos = $names | ForEach-Object {
        $p = Join-Path $VideosFolder $_
        if (Test-Path $p) { Get-Item $p } else { Write-Warning "Video not found, skipping: $p" }
    }
}
else {
    $videos = @(Get-ChildItem -Path $VideosFolder -File |
        Where-Object { $_.Extension -in $videoExtensions } | Sort-Object Name)
}

if (-not $videos -or $videos.Count -eq 0) {
    Write-Host "No video files to process."
    exit 0
}

Write-Host "Found $($videos.Count) video file(s) to consider."

$processed = 0
$skippedExisting = 0
$skippedNoCrop = 0
$failed = 0

$counter = 0
foreach ($video in $videos) {

    $counter++
    $baseName = $video.BaseName
    $outputDir = if ($OutputNextToVideo) { $video.DirectoryName } else { $OutputFolder }
    $cropFile = Join-Path $CropsFolder "$baseName.txt"
    $logFile = Join-Path $LogsFolder "$baseName.log"

    Write-Host ""
    Write-Host "======================================================"
    Write-Host "[$counter/$($videos.Count)] $($video.Name)"
    Write-Host "======================================================"

    $existingOutputs = @(Get-VersionedOutputs -Folder $outputDir -BaseName $baseName -Format $OutputFormat)
    $legacyOutput = Join-Path $outputDir "$baseName.$OutputFormat"
    $hasExistingOutput = $existingOutputs.Count -gt 0 -or (Test-Path -LiteralPath $legacyOutput)
    if ($hasExistingOutput -and -not $Overwrite) {
        $existingPath = if ($existingOutputs.Count -gt 0) { $existingOutputs[-1].FullName } else { $legacyOutput }
        Write-Host "Subtitle already exists at '$existingPath'. Skipping (enable new-version output to process again)."
        $skippedExisting++
        continue
    }
    $subtitleFile = Get-NextVersionedOutput -Folder $outputDir -BaseName $baseName -Format $OutputFormat

    if (-not (Test-Path $cropFile)) {
        Write-Host "No crop box found at '$cropFile'. Pick one first (Gui.ps1 'Pick Crop', or select_crop.py). Skipping." -ForegroundColor Yellow
        $skippedNoCrop++
        continue
    }
    $cropLines = @(Get-Content -LiteralPath $cropFile)
    $crop = $cropLines[0].Trim()
    $subtitleColor = $null
    foreach ($line in $cropLines | Select-Object -Skip 1) {
        if ($line -match '^color=(\d+),(\d+),(\d+)$') {
            $rgb = @([int]$Matches[1], [int]$Matches[2], [int]$Matches[3])
            if ($rgb | Where-Object { $_ -lt 0 -or $_ -gt 255 }) {
                Write-Error "Invalid sampled subtitle color in '$cropFile': channels must be 0-255."
            }
            $subtitleColor = $rgb -join ","
        }
        elseif ($line -match '^color=') {
            Write-Error "Invalid sampled subtitle color in '$cropFile'. Expected color=R,G,B."
        }
    }

    $durationRaw = & ffprobe -v error -show_entries format=duration `
        -of default=noprint_wrappers=1:nokey=1 $video.FullName
    if ($LASTEXITCODE -ne 0 -or -not $durationRaw) {
        Write-Host "Failed to detect duration via ffprobe for '$($video.Name)'. Skipping." -ForegroundColor Red
        $failed++
        continue
    }
    $duration = [math]::Ceiling([double]::Parse($durationRaw.Trim(), [System.Globalization.CultureInfo]::InvariantCulture))

    $pyArgs = @(
        $EngineScript,
        $video.FullName,
        $subtitleFile,
        "--start", "0",
        "--duration", $duration,
        "--fps", $Fps,
        "--crop", $crop,
        "--engine", $Engine,
        "--language", $Language,
        "--consensus-frames", $ConsensusFrames,
        "--output-format", $OutputFormat
    )
    if ($Engine -eq "openai") { $pyArgs += @("--openai-model", $OpenAiModel) }
    if ($subtitleColor) { $pyArgs += @("--subtitle-color", $subtitleColor) }
    if ($LimitSegments -gt 0) { $pyArgs += @("--limit-segments", $LimitSegments) }
    if ($InteractiveReview) { $pyArgs += "--interactive-review" }
    if ($LlmCorrect) {
        $pyArgs += @("--llm-correct", "--llm-model", $LlmModel, "--llm-host", $LlmHost)
        if ($Glossary) { $pyArgs += @("--glossary", $Glossary) }
    }
    if ($TrainingDataDir) { $pyArgs += @("--training-data-dir", $TrainingDataDir) }
    if ($MetadataFolder) { $pyArgs += @("--metadata-dir", $MetadataFolder) }

    Write-Host "Duration: ${duration}s | Engine: $Engine | Language: $Language | Crop: $crop"
    Write-Host "Output: $subtitleFile"

    & $PythonExe -u @pyArgs 2>&1 | Tee-Object -FilePath $logFile

    if ($LASTEXITCODE -eq 0) {
        Write-Host "Extraction completed." -ForegroundColor Green
        $processed++

        if ($ReocrFlagged) {
            Write-Host ""
            Write-Host "Re-OCR-ing [OCR UNCERTAIN] lines with GPT-4o ..."
            $reocrArgs = @(
                $ReocrScript,
                $video.FullName,
                $subtitleFile,
                "--crop", $crop,
                "--language", $Language,
                "--openai-model", $OpenAiModel,
                "--consensus-frames", $ConsensusFrames
            )
            if ($subtitleColor) { $reocrArgs += @("--subtitle-color", $subtitleColor) }
            & $PythonExe -u @reocrArgs 2>&1 | Tee-Object -FilePath $logFile -Append
            if ($LASTEXITCODE -ne 0) {
                Write-Host "GPT-4o re-OCR pass failed (exit code $LASTEXITCODE) - flagged lines kept as-is." -ForegroundColor Yellow
            }
        }
    }
    else {
        Write-Host "Extraction failed (exit code $LASTEXITCODE)." -ForegroundColor Red
        $failed++
    }
}

Write-Host ""
Write-Host "===== Batch finished ====="
Write-Host "Processed:            $processed"
Write-Host "Skipped (had output): $skippedExisting"
Write-Host "Skipped (no crop):    $skippedNoCrop"
Write-Host "Failed:               $failed"

if ($failed -gt 0 -or $skippedNoCrop -gt 0) { exit 1 }
exit 0
