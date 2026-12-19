# Zimbo

A Windows toolkit for extracting **burned-in (hard-coded) Hebrew or English
subtitles** from video files via OCR, with an optional local-LLM correction
pass, a PySide6 desktop GUI, and an opt-in pipeline for collecting data to
later fine-tune the Surya OCR model.

## Versioning

The current version is defined in `bin\zimbo_version.py` and is exposed by
`python .\bin\zimbo_gui.py --version` and **Help > About Zimbo**. Versions use
semantic versioning (`MAJOR.MINOR.PATCH`). Release tags use the `v` prefix, for
example `v0.1.0`.

To release a version, update `__version__`, build and verify the application,
commit the changes, then tag that commit:

```
git tag -a v0.1.0 -m "Zimbo 0.1.0"
git push origin v0.1.0
```

For a guided release, run the interactive pipeline from the repository root:

```
python .\bin\commit_pipeline.py
```

It refreshes Git metadata from `origin`, checks whether the branch is behind,
shows the pending changes and previous commit, suggests patch/minor/major
versions, updates release metadata, runs Python syntax checks, GUI smoke tests,
unit tests, and a Windows build, then asks for final confirmation before
staging all changes, committing, and creating the `vMAJOR.MINOR.PATCH` tag.
Use `--dry-run` to run preparation and validation without creating a commit or
tag, or `--no-fetch` when remote access is unavailable.

## Requirements

- Python 3.11 (`python` on PATH)
- GUI/build packages from `requirements-gui.txt` (PySide6 and PyInstaller)
- `ffmpeg` / `ffprobe` on PATH
- Python packages: `surya-ocr` (for the `surya` engine), `pytesseract` +
  a Tesseract install with the Hebrew (`heb`) language pack for Hebrew or
  English (`eng`) pack for English (for the `tesseract` engine), `openai`
  (only if using the `openai` engine),
  `Pillow`, `tkinter` (for `select_crop.py`), `wordfreq` (used to flag
  severely garbled OCR output - see step 4 below)
- [Ollama](https://ollama.com) running locally with a multilingual model
  pulled (default: `aya-expanse:8b`) - only needed if you enable the LLM
  correction pass
- An `OPENAI_API_KEY` environment variable - only needed if using
  `--engine openai`

## Quick start (GUI)

The project source and Python environment are in `bin\`.
From the project folder, run the launcher to start the GUI from its current
Python source without rebuilding:

```
.\test_gui.exe
```

To run the GUI directly from source, or install its GUI requirements:

```
Set-Location .\bin
python -m pip install -r requirements-gui.txt
python zimbo_gui.py
```

In the GUI, use **Project > New Project** or **Project > Project Settings…**
to choose a project folder (for example, `E:\AI_PROJ\RealMonsters_OCR`), set a
Project Name, edit its videos/subtitles/crops/logs/training-data folders, and
choose the project JSON file location. The name defaults to the project root
folder, and the JSON filename is `<Project Name>_zimboproject.json`. Changing
the name renames the existing JSON in its current folder. **Options > OCR
Options…** and **Options > Training…** open the corresponding settings
windows. Project paths and workflow options are stored in the project JSON;
the last-opened project and dark-mode preference stay in `bin\.user-data\config.json`.
The OpenAI API key is protected separately in the current
Windows user's registry. Folder selections display using
Windows path separators.

Saving a new project creates its missing video, subtitle, crop, training-data,
and log folders. Zimbo offers to move video files from the project folder
itself into the Videos folder; subfolders are not searched. Name conflicts are
renamed rather than overwritten.

On launch, the welcome window offers **Create New Project** and **Open
Existing Project…**. Creating a project opens Project Settings; opening an
existing project loads its selected JSON file. **Open Last Project** reopens
the last project saved in the application settings.

Unless a step says otherwise, run the remaining commands from `bin\`;
working folders such as `videos\`, `models\`, and `training_data\` are there.

### Build the Windows EXE

Run:

```
python .\bin\build_windows.py
```

The build creates the runnable app at `build\Zimbo\Zimbo.exe`, with its
required `_internal\` folder beside it. Do not run PyInstaller's intermediate
`bin\build\Zimbo\Zimbo.exe`; it is not the complete application. The built
EXE reflects the source at build time; rebuild it after source changes.
The EXE
packages the GUI; the OCR backend still uses the installed Python 3.11
environment and OCR packages listed above, plus
`ffmpeg`/`ffprobe` on `PATH`. Model weights and application-wide settings
remain alongside the software in `bin\models\` and `bin\.user-data\`.
This keeps the app
package manageable while preserving the existing OCR runtime.

To rebuild the source-mode launcher, run from the project folder:

```
.\bin\.venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath . --workpath .\bin\.pyinstaller-work\launcher .\bin\test_gui.spec
```

1. Use **Project > New Project** to create a project, or **Project > Open
   Project…** to load an existing JSON file. In **Project Settings…**, set
   the project name and root, then edit any of the default subfolders:
   - `videos\` - put your source video files here
   - `crops\` - one `<basename>.txt` crop box per video (written by
     "Pick Crop")
   - `subtitles\` - default output location for versioned `.srt` or `.ass` files
   - `logs\` - one `<basename>.log` per video's OCR run
   - `training_data\` - collected frames, manifests, and training datasets
   Folder paths must stay inside the project root and are stored relative to
   it in the JSON file. The JSON file itself can be browsed to another
   location.
2. Click **Refresh** to list videos found under `videos\`. The list shows,
   per video, whether it has a crop box, an existing subtitle in the selected
   format, and a log file.
3. Check the videos you want to process, then click **Pick Crop** to
   interactively draw the subtitle region for any that don't have one yet
   (opens `select_crop.py`: scrub to a frame showing a subtitle, drag a
   box over it, optionally enable **Sample subtitle fill color** and brush
   along the solid fill of a subtitle letter, then press Enter/click "Use
   this crop"). The sampled color is saved with the crop settings and used
   as an OCR-preprocessing cue; it does not affect which frames are sent to
   OCR.
4. Configure output in **Project > Project Settings…**, OCR in
   **Options > OCR Options…**, and optional Surya data in
   **Options > Training…**. The title bar uses Windows-style Segoe UI text,
   standard minimize/maximize/restore/close controls, and a sun/moon theme
   toggle, also available on the welcome screen.
5. Click **Run**. The progress bar shows the current video and action,
   including OCR progress and ETA when available. The pinned **Log** panel
   opens while an action is running and closes when all actions finish. Click
   **Log** to reopen it; closing it does not stop logging. **Stop** stops the batch.
   A failed video remains noted in the progress bar while the batch continues.
   You can select a different video to view its subtitles during a run;
   changing the checked batch selection is disabled until the run ends.
   **Run from current position** reprocesses the selected video's generated
   subtitle from the player's position to the end. If the position is inside
   a caption, processing starts at that caption's beginning. Completed captions
   are saved directly to the Generated Subtitle as processing advances.
   Earlier and unprocessed captions remain visible; stopping or a failure keeps
   the completed captions. My Subtitle is not changed.

## GUI reference

### Subtitle output location

| Option | Behavior |
|---|---|
| Project's `\subtitles` folder | Default. Output goes to `<project>\subtitles\<basename>_v001.<format>`. |
| Next to each video file | Output is written beside its source video, e.g. `<project>\videos\<basename>_v001.ass`. |

The **Subtitle format** dropdown selects SRT or ASS. ASS uses a default
white, outlined, bottom-centered style. Existing outputs are skipped by
default; checking **Create a new version** preserves them and generates the
next available version number.

### Video player and paired subtitle editors

The OCR Controls, Video Player, Generated Subtitle, My Subtitle, and Log
panels can be moved by dragging their title bars. Use the title-bar detach
and pin icons to float a panel or return it to the workspace. The close button hides a
panel; use **View > Window** to show or hide it again. Drag the visible lines
between docked panels to resize them.
The layout tabs on the menu line select workspaces. OCR is available; Edit,
Transcribe, and Translate are not yet available.

The maximized main window keeps the OCR controls on the left. On the right,
the selected video's player sits above two subtitle panes. Use **Play**, **Stop**,
the seek bar, and volume control below the video. Selecting a video loads it
without starting playback; single-click the video to toggle play/pause. The
currently active **My Subtitle** caption is overlaid on the video. The generated and
personal subtitle cue rows, selection,
and vertical scrolling stay aligned. **Generated subtitle** is read-only;
select one or more rows and click **Populate ➤** to copy their timing and captions
into the matching personal subtitle rows. Populated captions automatically
receive the same RTL controls as the **RTL** button. The current row's OCR crop appears below the
generated grid. Use the selection boxes or Ctrl-click/Shift-click to select
captions in either pane; these boxes do not control deletion. **Process selected
captions** reruns the configured OCR and optional AI processing for all selected
generated captions. **Select bad captions** replaces the current selection with
generated captions marked `OCR UNCERTAIN`, excluding rows marked with a red X in
My Subtitle and rows whose My Subtitle text or timing differs from the generated
caption. Automatic RTL controls and ASS timestamp rounding are ignored. It cannot
identify unmarked OCR mistakes. Captions that remain uncertain, or whose ASS inline
formatting cannot be preserved, are left unchanged and reported in the log
while processing continues. Each successful result is saved and displayed as it
finishes; stopping the run keeps completed captions. Selected-caption Surya runs
use a smaller recognition batch to reduce memory use. If OCR still runs out of
memory, processing stops and unchanged captions are listed in the log for retry.
After a GUI run finishes or is stopped, Zimbo asks Ollama to unload the local
AI model if that run used it. This also applies when closing during a run;
failures are reported in the log. Other apps using the same model may need to
reload it.
Both targeted actions
leave My Subtitle unchanged and are unavailable when training-data collection
is enabled. If Surya cannot read a selected caption, Zimbo also tries a
high-confidence Tesseract retry without the sampled color and accepts it only
when a majority of at least three sampled frames agree. The **My Subtitle** grid remains editable for caption
text and start/end times; the text editor below it edits the selected caption.
Select one or more included captions and click **RTL**, or click **RTL ALL**
for every included caption, to add right-to-left Unicode controls using the
same per-line approach as Subtitle Edit. Uncertain OCR captions appear in red.
For ASS files, **Style** changes the font, colors, alignment, and margins for
all subtitle styles. Inline ASS formatting can override these settings. The
video overlay previews the selected style approximately; SRT editing remains
available without ASS styling.
Drag subtitle column borders to resize them; scroll horizontally when columns
do not fit.
Changes are staged in memory. Click **Save** to create or update the
sibling file named `<generated-name>_my.srt` or
`<generated-name>_my.ass`; saving does not change the generated OCR output.
Use **File > Import My Subtitle** to replace the selected video's staged
personal subtitle with an ASS or SRT file. SRT imports are converted to ASS
after confirmation; timing is rounded to centiseconds and some SRT formatting
may not be retained. Click **Save** to write the imported subtitle. If the
video previously used `_my.srt`, it remains unchanged and the saved `_my.ass`
becomes the active personal subtitle. A small format-preference file beside the
generated subtitle remembers this choice.
**File > Export My Subtitle** copies the saved personal subtitle in its
existing format; unsaved editor changes are not included.
Double-click a cue in either grid to seek to its start and play the video.
Click the green check or red cross in the **My Subtitle** grid's **#** column to
include or exclude a cue. Excluded cues remain visible as `[Deleted]` and are
omitted only when you save. Click the cross again to restore the cue, or use
**Populate ➤** to restore the generated text.
When an existing `_my` file is loaded or reloaded, generated cues missing from
that file are marked as deleted; editing the file externally can also restore
them. Newly generated cues arriving while the editor is open are staged for
review and are not written to `_my` until you save.
Use Ctrl-click or Shift-click to select multiple captions; the caption editor
is disabled until exactly one is selected. **Toggle selected** toggles all
selected captions.

New OCR runs save each representative subtitle crop and a cue-to-image JSON
mapping under the project's `metadata\subtitle_crops\` folder. Existing
subtitles produced before this feature can generate and save a crop preview
on demand by extracting a frame at the cue midpoint from the selected video,
using its `crops\<video-name>.txt` crop box. FFmpeg and a crop box are required.
Extracted OCR frames are always retained beside the subtitle output; there is
no setting to discard them. If a cue has no recoverable PNG, the preview box
states that one is unavailable.
The editor prefers the selected subtitle format, but displays the other
format when that is the only existing output; the displayed file path shows
which format is open.

New OCR cues appear in the staged editor without writing `_my`. Existing
manual corrections are kept. Switching videos, reloading, or closing with
unsaved edits asks whether to save, discard, or cancel. Changes made to
`_my` in another app trigger a reload prompt when you return focus to the
OCR window; saving over external changes requires confirmation.
When a subtitle is opened, its old `_fixed` file is renamed to `_my` if no
`_my` file exists. If both exist, `_my` is used and `_fixed` is left untouched.

### OCR Options

Open this window from **Options > OCR Options…**. Project-specific OCR
choices are saved to the active project file.

| Option | Meaning |
|---|---|
| Engine | `surya` (local, offline, no API cost, slower on CPU), `openai` (needs `OPENAI_API_KEY`, billed per call), `tesseract` (local, fastest, generally least accurate on stylized fonts). |
| Surya Settings | Visible when `Engine: Surya` is selected. Opens Surya checkpoint and interactive-review settings. |
| Language | Choose Hebrew (default) or English. OCR results that do not predominantly use the selected language's script are skipped. Surya has no per-call language hint, so this selection filters its results; Tesseract/OpenAI also receive the language choice. |
| OpenAI Settings (next to Engine) | Opens the OpenAI API key/model dialog - see below. Only needed when using `Engine: openai` or "Use GPT4o for flagged lines". |
| Consensus frames | How many distinct frames per detected subtitle segment to OCR and "vote" across (`surya`/`openai` only; ignored for `tesseract`). Higher = more robust to a single blurry/compressed frame, but proportionally slower/costlier. `1` disables voting. |
| Sample FPS | How many frames per second are sampled from the video to detect when a caption appears/changes/disappears. Higher = more precise segment timing but slower extraction; lower = faster but can blur together quick caption changes. |
| Limit segments (0 = all) | Only OCR the first N detected segments - useful for cheaply testing quality/cost before committing to a full run. |
| Create a new version | Start from the beginning in the next version without overwriting earlier files. |
| Automatically resume processing from last timing if a subtitle file exists | Resume the latest generated subtitle in the selected output folder and format, or create a new file if none exists. The last saved cue must match a detected segment or the run stops rather than risk duplicating or skipping captions. **Limit segments** applies only to new files, not resumed files. This option cannot be combined with **Create a new version**. |
| Fix subtitle text with local LLM (Ollama) | After OCR, runs a correction pass over the finished subtitle entries via a local Ollama server, using each line's neighbors (and an optional glossary) as context to fix likely character-level OCR errors in the selected language. In Hebrew mode, it considers context-supported פ/כ and ר/ה confusions, and the common exclamation-mark/ו confusion. Uncertain-marker lines are left for manual review. Any suspicious/garbled model output falls back to the original OCR text. |
| Model / Host | Which Ollama model/server to use for the correction pass. |
| Glossary file (optional) | A plain-text file, one term per line, of known-correct spellings (character names, show-specific slang, recurring phrases). This is how you "teach" the correction pass about a specific show: add any word it keeps misreading and it's given to the model as context on every line. |
| Use GPT4o for flagged lines | After OCR (and after the optional Ollama pass), automatically re-OCRs just the lines still marked `[OCR UNCERTAIN - please review/retype this line]` using GPT-4o vision, as part of the normal batch run for every checked video. See below. |

When neither automatic resume nor **Create a new version** is selected, Zimbo
asks what to do for each existing subtitle: **Yes** resumes it, **No** starts a
new version, and **Always yes** enables automatic resume for the project.

### Surya training data (optional)

Open **Options > Training…** to configure optional data collection, select its
project folder, build a dataset, or start learning from reviewed subtitles.
See [Building a Surya training dataset](#building-a-surya-training-dataset-phase-1)
below.

### OpenAI settings (API key + model) and GPT-4o re-OCR of flagged lines

A small **OpenAI Settings** button appears both next to the **Engine** dropdown
and next to **Use GPT4o for flagged lines**; either one opens the same
small dialog, kept separate from the main form so it doesn't need to grow
for this:

- **API key**: paste your key, optionally click **Test Key** to verify it
  against the OpenAI API, then click **Save**. Zimbo encrypts the key with
  Windows DPAPI for the current Windows user and stores it in
  `HKEY_CURRENT_USER\Software\Zimbo`. A key from an older settings file is
  migrated on launch; the old plaintext entry is removed only after it has
  been secured. DPAPI protects the stored value, not against other software
  running as the same user. The model remains in project settings.
  Once saved, the key is set as `OPENAI_API_KEY` for
  every process this GUI launches for the rest of the session (and
  automatically again on the next GUI launch) - you no longer need to set
  the environment variable yourself before using `Engine: openai` or the
  checkbox below.
- **Model**: which OpenAI vision model to use, both for `Engine: openai`
  and for the flagged-line re-OCR pass (default `gpt-4o`).

Checking **Use GPT4o for flagged lines** adds one more stage to the batch
run for every checked video (after extraction, and after the optional
Ollama correction pass): it finds every subtitle line still carrying the
`[OCR UNCERTAIN - please review/retype this line]` marker, re-extracts a
few frames spanning just that line's time range (reusing the video's
saved crop box), and re-OCRs each with GPT-4o vision (`reocr_flagged.py`).
A line that now OCRs cleanly has the marker removed and its text
replaced; a line that's still uncertain keeps only the marker, so untrusted
OCR text isn't presented as dialogue. The original subtitle file is backed
up to `<name>.<format>.bak` first. This is meant as a cheap, targeted pass -
only the handful of already-flagged lines are sent to the API for each video,
instead of re-running the whole episode through the (slower, costlier)
`openai` engine. Progress for this stage ("GPT-4o re-OCR n/total: ...")
shows in the same status/stage line as the rest of the batch.

The checkbox is automatically unchecked and disabled whenever
`Engine: openai` is selected: in that case a flagged line already means
GPT-4o itself failed to read that frame, so re-OCRing it with GPT-4o
again on more frames from the same time range is very unlikely to help.
It's re-enabled automatically when switching back to `surya`/`tesseract`.

## The pipeline, step by step

`zimbo_gui.py` (or the packaged `Zimbo.exe`) -> `select_crop.py` (crop picking) and `run_batch.py`
(orchestration) -> `extract_subs.py` (the actual OCR/LLM engine) ->
external tools (ffmpeg/ffprobe, Tesseract, Ollama).


For each video, `extract_subs.py`:

1. Uses `ffmpeg` to extract frames (cropped to the subtitle region) at the
   chosen sample FPS.
2. Compares consecutive frames (perceptual diff on the cropped region) to
   find subtitle segments - contiguous frame ranges where a caption is
   present (appear / change / disappear boundaries).
3. OCRs one representative frame per segment (or several, if using
   consensus voting) with the chosen engine. Surya samples across the
   segment and favors a high-confidence reading over a longer reading
   contaminated by a brief visual overlay. Only the plain OCR text (plus
   neighboring lines/glossary) is ever sent to the LLM correction step -
   no image data is included in that request. The OpenAI *engine* (not the
   correction step) does see images, but only during the initial OCR pass.
   If a Surya reading remains uncertain and subtitle strokes touch the bottom
   of the crop, Zimbo retries with a temporarily taller crop, bounded by the
   video frame. The saved crop is not changed. This retry uses at least three
   frames and still requires agreement; if it fails, normal review applies.
   When Hebrew exclamation marks are confused with a final `י`, a majority
   can resolve the ambiguity only if an actual frame agrees with all voted
   words; this special vote rejects other word conflicts.
   If the highest-confidence reading in the winning Surya group remains
   garbled, Zimbo checks the other readings in that group before giving up;
   readings outside the majority group are not promoted.
4. **Language selection**: the selected language (Hebrew or English) is
   passed to Tesseract and OpenAI. Surya has no per-call language hint, so
   its output is filtered by the selected script. Text that doesn't match
   the selected language is skipped rather than written into the subtitle file.
5. **Garbled-text safety net**: a line can still come back in the selected
   language's script but be unreadable nonsense (not a wrong-script drift, and
   not fixable by the optional LLM pass either, since a model asked to
   lightly edit total noise tends to make a small tweak that still looks
   like "a plausible minor fix" while remaining just as unreadable). The
   tool flags this independently of whether the LLM correction pass is
   enabled, using three deterministic, non-LLM checks, any one of which
   is enough to replace the OCR text with the `[OCR UNCERTAIN ...]` marker
   while keeping its timestamp for review:
   - In Hebrew mode, an implausible run of 3+ identical Hebrew letters in
     a row (normal Hebrew spelling never does this - it's a classic sign
     of an OCR engine misreading a cluster of similar-looking strokes).
   - Too large a fraction of a line's words not being recognized as real
     words in the selected language (via the `wordfreq` dictionary). Any
     words from your glossary file are excluded from this check first. In
     Hebrew, two or more words absent from the frequency list also trigger
     a retry, even if common words separate them.
   - Degenerate repetition: the same short phrase repeated many times in a
     row (e.g. "the sent of the sent of the sent of..."), a sign of a
     vision-model decoding loop rather than a one-off misread. A single
     *word* repeated 3x ("why? why? why?") is left alone since that's
     normal dialogue emphasis, not a loop - it takes many more repeats of
     a lone word, or just 3+ repeats of a longer phrase, to get flagged.
   This detection is probabilistic, not perfect. The broader checks were
   validated against a real-world dataset of ~470 corrected lines, but the
   added Hebrew unseen-word trigger has not been included in that measurement.
   Lines it misses still rely on you spotting them during review - it's a net,
   not a guarantee.
6. Near-duplicate consecutive entries (the same caption re-detected across
   several segments, e.g. due to a brief flicker/encoder-noise false
   split) are merged into one entry spanning the full time range. Entries
   with a different number of lines, or either one flagged as uncertain,
   are never merged into each other.
7. Writes the timed `.srt` or `.ass` file (checkpointed after every
   segment/entry, so an interruption never loses already-completed work).
   Restart an interrupted command with `--resume` to load that subtitle file
   and continue after the last saved caption; resume is refused if its
   timestamp cannot be matched unambiguously to a detected segment. The run log also records
   each segment's OCR text and the source frame paths for visual review.
   If OCR runs out of memory, free memory before resuming. Windows file locks
   are retried briefly; if saving still fails, close applications holding the
   generated subtitle and resume. Resume does not redo earlier uncertain lines.
8. If enabled, runs the local-LLM correction pass over the finished
   entries (skipping flagged/uncertain lines entirely - there's nothing
   sane for the LLM to "correct" in text that already drifted to the
   wrong script or was flagged as garbled).
9. If `--training-data-dir`/"Collect training data" is enabled, saves a
   copy of each entry's representative frame plus a manifest (see below).

## Known limitations

- Surya OCR runs on CPU in this environment (`torch.set_num_threads(...)`)
  - no GPU is currently used for inference.
- There is no per-call language hint in the installed `surya-ocr` version;
  its OCR output is filtered afterward by the selected language (see step 4).
- Frame detection is still heuristic. Animated scene details can produce
  extra candidate segments and OCR work, but text in a different language
  is skipped rather than written to the selected subtitle format.
- The garbled-text detection (step 5 above) is heuristic, not a true
  language model - it catches a meaningful minority of badly garbled
  lines, not all of them. If a video has a lot of hard-to-read frames
  (fast action scenes, heavy compression, etc.), expect to still manually
  catch some errors during review even with these checks enabled.

## Building a Surya training dataset (Phase 1)

If Surya keeps misreading certain text, you can collect your own
corrected examples toward eventually fine-tuning it. This is "Phase 1" of
that plan - it collects and consolidates examples that can be used by the
fine-tuning controls in [Surya Settings](#surya-settings-gui).

### 1. Collect while running

In the GUI, check **"Collect training data (frames + text) during this
run"** and pick a folder (defaults to `<project>\training_data`). For
every video processed this way, after the run finishes you'll get:

```
<training_data>\<video-basename>\
  images\seg_00001.png, seg_00002.png, ...
  manifest.jsonl   # one JSON line per kept entry: index, file_name, start, end, text
```

The `text` in `manifest.jsonl` is just a snapshot of what was in the
subtitle file when the run finished - it's a convenience default, not the final
word.

### 2. Review/correct the subtitles

Open the resulting `.srt` or `.ass` file(s) and fix anything wrong, in particular
any line still starting with `[OCR UNCERTAIN - please review/retype this
line]` - retype what the line actually says. Don't add or remove caption
entries (that would desync the text from its saved frame image); only
edit text in place.

### 3. Build the consolidated dataset

Click **"Build Dataset..."** in the GUI (or run
`build_training_dataset.py` directly - see `--help`). This:

- Re-reads each video's *current* `.srt` or `.ass` (picking up your corrections,
  not the frozen manifest snapshot).
- Matches each line back to its saved frame image by entry index.
- Skips any video whose subtitle entry count no longer matches its manifest
  (e.g. you added/removed a caption) - a warning is printed so you know to
  re-run extraction with training-data collection for that video.
- Drops any line still flagged `[OCR UNCERTAIN ...]` (i.e. you didn't get
  around to retyping it).
- Writes one consolidated dataset in the HuggingFace "imagefolder"
  convention under `<training_data>\_dataset\` (`images\` +
  `metadata.jsonl`), ready for `datasets.load_dataset("imagefolder",
  data_dir=...)`.

### Learn from reviewed subtitle files

For corrected subtitles that already have reliable timings, save them with
`_learn` before the extension, for example `Episode_learn.srt` or
`Episode_learn.ass`. The GUI's **Learn...** button lets you select one or
more such files. Each is paired with the same-basename video in `videos\`
and its crop file. A new versioned `_learned_dataset_vNNN` is created; it
carries forward the existing E07 258-pair dataset (and the prior learned
dataset) and adds new examples. Identical image/text pairs are deduplicated.
Use **Surya Settings** to fine-tune from the resulting dataset.

## Surya Settings (GUI)

Select **Surya** in the Engine dropdown and click **Surya Settings** to:

- Enable interactive frame review for uncertain OCR lines.
- Select a local fine-tuned checkpoint. Leave it blank to use Surya's stock
  model; the selected checkpoint is passed to the OCR process through
  `SURYA_OCR_CHECKPOINT`.
- Build a training dataset from a corrected ASS file and its matching video.
  The GUI writes it to a new folder under the training-data directory, so an
  earlier dataset is not overwritten.
- Use the main GUI's **Learn...** button to add selected `_learn.srt` and
  `_learn.ass` files to a versioned dataset seeded with the existing E07 pairs.
- Fine-tune from any imagefolder dataset, including ASS-built datasets and
  datasets collected and consolidated by the existing GUI workflow. Epochs,
  batch size, gradient accumulation, and learning rate are configurable.

Fine-tuning runs as an auxiliary task, with output streamed to the GUI log.
It requires the project's Python environment and can be very slow or run out
of memory on CPU; the GUI warns when no CUDA GPU is detected. After training
completes, select its output folder as the custom checkpoint in **Surya
Settings**. New checkpoints are saved in incrementing folders such as
`training_data\surya_v001`, `training_data\surya_v002`, and so on.

The Windows installer is intentionally deferred until a fine-tuned checkpoint
has been successfully produced so the installer can include it. The current
machine has the E07 training dataset but no trained checkpoint.

## File reference

| File | Purpose |
|---|---|
| `zimbo_gui.py` | Main PySide6 GUI; `Zimbo.exe` is built from this entry point. |
| `build_windows.py` / `Zimbo.spec` | Build the onedir Windows GUI executable. |
| `run_batch.py` | Batch orchestrator: resolves crop boxes/durations and calls `extract_subs.py` once per video. Run `python run_batch.py --help` for command-line options. |
| `extract_subs.py` | The actual OCR + segment-detection + merge + LLM-correction engine. Run `python extract_subs.py --help` for the full CLI. |
| `select_crop.py` | Interactive crop-box picker, invoked by the GUI's "Pick Crop" button. |
| `build_training_dataset.py` | Stage-2 dataset consolidator for the Surya training-data workflow above. Run `python build_training_dataset.py --help` for the full CLI. |
| `build_learn_dataset.py` | Combines reviewed `_learn.srt` / `_learn.ass` files with existing imagefolder datasets. |
| `Legacy\` | Superseded standalone scripts kept for reference only - not used by the GUI or any active script. |

## Project folder layout (created/used under your chosen project folder)

```
<project>\
  videos\         source video files
  crops\          one "<basename>.txt" crop box per video
  subtitles\      versioned SRT/ASS output "<basename>_vNNN.<format>"
  logs\           one "<basename>.log" per video's OCR run
  training_data\  (optional) Surya fine-tuning dataset collection - see above
  metadata\       subtitle cue-to-OCR-crop mappings and PNG images
  <project-name>_zimboproject.json  project-specific paths and options
```

The project JSON can be stored elsewhere and the folder paths remain relative
to the chosen project root. The app's `models\` cache and `.user-data\`
settings stay with the software under `bin\`; they are not stored in the
selected project folder.
