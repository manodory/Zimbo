<#
.SYNOPSIS
    Graphical front-end for the burned-in subtitle OCR toolkit: pick a
    project folder, pick crop boxes, choose an OCR engine/options, and
    batch-run extraction (with optional local-LLM subtitle correction).

.DESCRIPTION
    Wraps the scripts in this folder:
      - select_crop.py  (interactive per-video crop-box picker)
      - Run-Batch.ps1   (batch runner over extract_subs.py)
      - extract_subs.py (the actual OCR + optional --llm-correct engine)

    Expects a project folder containing (or able to have created) these
    subfolders:
      <base>\videos     - source video files to process
      <base>\crops      - one "<basename>.txt" crop box per video
      <base>\subtitles  - output "<basename>.srt" per video
      <base>\logs       - one "<basename>.log" per video's OCR run

.EXAMPLE
    .\Gui.ps1
    (double-click, or right-click -> "Run with PowerShell")
#>

# WinForms requires an STA thread. Re-launch self under -STA if needed.
if ([System.Threading.Thread]::CurrentThread.ApartmentState -ne 'STA') {
    $hostExe = (Get-Process -Id $PID).Path
    Start-Process -FilePath $hostExe -ArgumentList @(
        '-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`""
    ) | Out-Null
    exit
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$ScriptRoot = $PSScriptRoot
$SuryaModelCache = Join-Path $ScriptRoot "models"
$env:MODEL_CACHE_DIR = $SuryaModelCache
$BatchScript = Join-Path $ScriptRoot "Run-Batch.ps1"
$CropScript = Join-Path $ScriptRoot "select_crop.py"
$VideoExtensions = @(".mp4", ".mkv", ".avi", ".mov", ".wmv", ".mpg", ".mpeg")

function Find-PythonExe {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return "python"
}
$PythonExe = Find-PythonExe

# ---------------------------------------------------------------------
# OpenAI API key config (persisted outside the repo, under %APPDATA%)
# ---------------------------------------------------------------------
#
# NOTE: these use $global:, not $script:. The Settings dialog's Save/Test/
# Enter handlers are wrapped in .GetNewClosure() (required so they can see
# $txtKey etc. from the dialog function's scope), but GetNewClosure() also
# clones the scriptblock's own private "script:" scope - so a $script:
# variable written inside one of those handlers only updates that private
# clone and never reaches the real variable here. $global: is a single,
# un-cloned scope, so it reads/writes the same variable everywhere.
$global:ConfigDir = Join-Path $env:APPDATA "SubsOCRExtract_Batch"
$global:ConfigFile = Join-Path $global:ConfigDir "config.json"
$global:OpenAiApiKey = ""
$global:OpenAiModel = "gpt-4o"
$global:SuryaCheckpoint = ""
$global:SuryaInteractiveReview = $false
$global:SuryaDatasetDir = ""

function Load-ApiConfig {
    if (Test-Path $global:ConfigFile) {
        try {
            $cfg = Get-Content $global:ConfigFile -Raw | ConvertFrom-Json
            if ($cfg.OpenAiApiKey) { $global:OpenAiApiKey = $cfg.OpenAiApiKey }
            if ($cfg.OpenAiModel) { $global:OpenAiModel = $cfg.OpenAiModel }
            if ($cfg.SuryaCheckpoint) { $global:SuryaCheckpoint = $cfg.SuryaCheckpoint }
            if ($null -ne $cfg.SuryaInteractiveReview) { $global:SuryaInteractiveReview = [bool]$cfg.SuryaInteractiveReview }
            if ($cfg.SuryaDatasetDir) { $global:SuryaDatasetDir = $cfg.SuryaDatasetDir }
        }
        catch {}
    }
    # Only override the inherited environment if this GUI actually has a
    # saved key - never clobber a key the user already set some other way.
    if ($global:OpenAiApiKey) { $env:OPENAI_API_KEY = $global:OpenAiApiKey }
}

function Save-ApiConfig {
    New-Item -ItemType Directory -Path $global:ConfigDir -Force | Out-Null
    @{
        OpenAiApiKey = $global:OpenAiApiKey
        OpenAiModel = $global:OpenAiModel
        SuryaCheckpoint = $global:SuryaCheckpoint
        SuryaInteractiveReview = $global:SuryaInteractiveReview
        SuryaDatasetDir = $global:SuryaDatasetDir
    } | ConvertTo-Json | Set-Content -Path $global:ConfigFile -Encoding utf8
    if ($global:OpenAiApiKey) { $env:OPENAI_API_KEY = $global:OpenAiApiKey }
}

Load-ApiConfig

# ---------------------------------------------------------------------
# Form layout
# ---------------------------------------------------------------------

$form = New-Object System.Windows.Forms.Form
$form.Text = "Subtitle OCR Extract - Batch Toolkit"
$form.Size = New-Object System.Drawing.Size(1600, 900)
$form.MinimumSize = New-Object System.Drawing.Size(1320, 800)
$form.StartPosition = "CenterScreen"
$form.WindowState = [System.Windows.Forms.FormWindowState]::Maximized

$toolTip = New-Object System.Windows.Forms.ToolTip

$lblBase = New-Object System.Windows.Forms.Label
$lblBase.Text = "Project folder:"
$lblBase.Location = New-Object System.Drawing.Point(10, 15)
$lblBase.AutoSize = $true

$txtBase = New-Object System.Windows.Forms.TextBox
$txtBase.Location = New-Object System.Drawing.Point(110, 12)
$txtBase.Size = New-Object System.Drawing.Size(580, 20)
$txtBase.Text = $ScriptRoot
$txtBase.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$btnBrowseBase = New-Object System.Windows.Forms.Button
$btnBrowseBase.Text = "Browse..."
$btnBrowseBase.Location = New-Object System.Drawing.Point(700, 10)
$btnBrowseBase.Size = New-Object System.Drawing.Size(95, 23)
$btnBrowseBase.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

$lblHint = New-Object System.Windows.Forms.Label
$lblHint.Text = "Expects <folder>\videos, \crops, \subtitles, \logs (created automatically if missing)."
$lblHint.Location = New-Object System.Drawing.Point(110, 36)
$lblHint.AutoSize = $true
$lblHint.ForeColor = [System.Drawing.Color]::DimGray

# --- Video list -------------------------------------------------------

$lblList = New-Object System.Windows.Forms.Label
$lblList.Text = "Videos (check the ones to process):"
$lblList.Location = New-Object System.Drawing.Point(10, 60)
$lblList.AutoSize = $true

$listVideos = New-Object System.Windows.Forms.ListView
$listVideos.Location = New-Object System.Drawing.Point(10, 80)
$listVideos.Size = New-Object System.Drawing.Size(785, 220)
$listVideos.View = "Details"
$listVideos.CheckBoxes = $true
$listVideos.FullRowSelect = $true
# Anchored only to Top here (not Bottom) so it keeps a fixed height like
# every section below it (grpOutput, grpOptions, ...). Those sections are
# positioned at fixed Y offsets with no layout container tying them to
# this list, so if this list were also Bottom-anchored (growing on
# maximize/resize) its button row would get pushed down independently and
# overlap the fixed sections below - which is exactly the bug this avoids.
# Only txtLog (the last control, nothing below it to overlap) grows.
$listVideos.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right
$listVideos.Columns.Add("Video", 460) | Out-Null
$listVideos.Columns.Add("Crop", 90) | Out-Null
$listVideos.Columns.Add("Subtitle", 90) | Out-Null
$listVideos.Columns.Add("Log", 110) | Out-Null

$btnRefresh = New-Object System.Windows.Forms.Button
$btnRefresh.Text = "Refresh"
$btnRefresh.Location = New-Object System.Drawing.Point(10, 306)
$btnRefresh.Size = New-Object System.Drawing.Size(90, 25)
$btnRefresh.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnSelectAll = New-Object System.Windows.Forms.Button
$btnSelectAll.Text = "Select All"
$btnSelectAll.Location = New-Object System.Drawing.Point(105, 306)
$btnSelectAll.Size = New-Object System.Drawing.Size(90, 25)
$btnSelectAll.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnSelectNone = New-Object System.Windows.Forms.Button
$btnSelectNone.Text = "Select None"
$btnSelectNone.Location = New-Object System.Drawing.Point(200, 306)
$btnSelectNone.Size = New-Object System.Drawing.Size(90, 25)
$btnSelectNone.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnSelectMissing = New-Object System.Windows.Forms.Button
$btnSelectMissing.Text = "Select Missing Subtitle"
$btnSelectMissing.Location = New-Object System.Drawing.Point(295, 306)
$btnSelectMissing.Size = New-Object System.Drawing.Size(140, 25)
$btnSelectMissing.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnPickCrop = New-Object System.Windows.Forms.Button
$btnPickCrop.Text = "Pick Crop for Checked"
$btnPickCrop.Location = New-Object System.Drawing.Point(620, 306)
$btnPickCrop.Size = New-Object System.Drawing.Size(175, 25)
$btnPickCrop.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

# --- Options ------------------------------------------------------------

$grpOutput = New-Object System.Windows.Forms.GroupBox
$grpOutput.Text = "Subtitle output location"
$grpOutput.Location = New-Object System.Drawing.Point(10, 340)
$grpOutput.Size = New-Object System.Drawing.Size(785, 50)
$grpOutput.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$radOutputProject = New-Object System.Windows.Forms.RadioButton
$radOutputProject.Text = "Project's \subtitles folder"
$radOutputProject.Location = New-Object System.Drawing.Point(15, 22)
$radOutputProject.AutoSize = $true
$radOutputProject.Checked = $true

$radOutputNextTo = New-Object System.Windows.Forms.RadioButton
$radOutputNextTo.Text = "Next to each video file"
$radOutputNextTo.Location = New-Object System.Drawing.Point(195, 22)
$radOutputNextTo.AutoSize = $true

$radOutputCustom = New-Object System.Windows.Forms.RadioButton
$radOutputCustom.Text = "Custom folder:"
$radOutputCustom.Location = New-Object System.Drawing.Point(355, 22)
$radOutputCustom.AutoSize = $true

$txtOutputCustom = New-Object System.Windows.Forms.TextBox
$txtOutputCustom.Location = New-Object System.Drawing.Point(465, 20)
$txtOutputCustom.Size = New-Object System.Drawing.Size(235, 20)
$txtOutputCustom.Enabled = $false
$txtOutputCustom.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$btnBrowseOutputCustom = New-Object System.Windows.Forms.Button
$btnBrowseOutputCustom.Text = "Browse..."
$btnBrowseOutputCustom.Location = New-Object System.Drawing.Point(705, 19)
$btnBrowseOutputCustom.Size = New-Object System.Drawing.Size(75, 23)
$btnBrowseOutputCustom.Enabled = $false
$btnBrowseOutputCustom.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

$grpOutput.Controls.AddRange(@(
        $radOutputProject, $radOutputNextTo, $radOutputCustom,
        $txtOutputCustom, $btnBrowseOutputCustom
    ))

$updateOutputCustomEnabled = {
    $txtOutputCustom.Enabled = $radOutputCustom.Checked
    $btnBrowseOutputCustom.Enabled = $radOutputCustom.Checked
    Update-VideoList
}
$radOutputProject.Add_CheckedChanged($updateOutputCustomEnabled)
$radOutputNextTo.Add_CheckedChanged($updateOutputCustomEnabled)
$radOutputCustom.Add_CheckedChanged($updateOutputCustomEnabled)
$btnBrowseOutputCustom.Add_Click({
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        if ($txtOutputCustom.Text -and (Test-Path $txtOutputCustom.Text)) { $dlg.SelectedPath = $txtOutputCustom.Text }
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
            $txtOutputCustom.Text = $dlg.SelectedPath
            Update-VideoList
        }
    })

# --- Options ------------------------------------------------------------

$grpOptions = New-Object System.Windows.Forms.GroupBox
$grpOptions.Text = "OCR Options"
$grpOptions.Location = New-Object System.Drawing.Point(10, 395)
$grpOptions.Size = New-Object System.Drawing.Size(785, 175)
$grpOptions.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$lblEngine = New-Object System.Windows.Forms.Label
$lblEngine.Text = "Engine:"
$lblEngine.Location = New-Object System.Drawing.Point(15, 28)
$lblEngine.AutoSize = $true

$cmbEngine = New-Object System.Windows.Forms.ComboBox
$cmbEngine.Location = New-Object System.Drawing.Point(90, 25)
$cmbEngine.Size = New-Object System.Drawing.Size(120, 20)
$cmbEngine.DropDownStyle = "DropDownList"
$script:EngineDisplayToValue = [ordered]@{
    "Surya"     = "surya"
    "OpenAI"    = "openai"
    "Tesseract" = "tesseract"
}
$cmbEngine.Items.AddRange(@($script:EngineDisplayToValue.Keys))
$cmbEngine.SelectedItem = "Surya"

function Get-SelectedEngine {
    # Translates the dropdown's display caption (e.g. "OpenAI") back to the
    # lowercase engine code used internally and passed to Run-Batch.ps1.
    $script:EngineDisplayToValue[[string]$cmbEngine.SelectedItem]
}

$lblLanguage = New-Object System.Windows.Forms.Label
$lblLanguage.Text = "Language:"
$lblLanguage.Location = New-Object System.Drawing.Point(235, 58)
$lblLanguage.AutoSize = $true

$cmbLanguage = New-Object System.Windows.Forms.ComboBox
$cmbLanguage.Location = New-Object System.Drawing.Point(300, 55)
$cmbLanguage.Size = New-Object System.Drawing.Size(95, 20)
$cmbLanguage.DropDownStyle = "DropDownList"
$script:LanguageDisplayToValue = [ordered]@{
    "Hebrew"  = "he"
    "English" = "en"
}
$cmbLanguage.Items.AddRange(@($script:LanguageDisplayToValue.Keys))
$cmbLanguage.SelectedItem = "Hebrew"

function Get-SelectedLanguage {
    $script:LanguageDisplayToValue[[string]$cmbLanguage.SelectedItem]
}

$btnSettingsEngine = New-Object System.Windows.Forms.Button
$btnSettingsEngine.Text = "OpenAI Settings"
$btnSettingsEngine.Location = New-Object System.Drawing.Point(235, 25)
$btnSettingsEngine.Size = New-Object System.Drawing.Size(130, 23)

$btnSuryaSettings = New-Object System.Windows.Forms.Button
$btnSuryaSettings.Text = "Surya Settings"
$btnSuryaSettings.Location = New-Object System.Drawing.Point(235, 25)
$btnSuryaSettings.Size = New-Object System.Drawing.Size(130, 23)
$btnSuryaSettings.Visible = $false

$lblConsensus = New-Object System.Windows.Forms.Label
$lblConsensus.Text = "Consensus frames:"
$lblConsensus.Location = New-Object System.Drawing.Point(450, 28)
$lblConsensus.AutoSize = $true

$numConsensus = New-Object System.Windows.Forms.NumericUpDown
$numConsensus.Location = New-Object System.Drawing.Point(580, 25)
$numConsensus.Size = New-Object System.Drawing.Size(50, 20)
$numConsensus.Minimum = 1
$numConsensus.Maximum = 10
$numConsensus.Value = 3

$lblFps = New-Object System.Windows.Forms.Label
$lblFps.Text = "Sample FPS:"
$lblFps.Location = New-Object System.Drawing.Point(650, 28)
$lblFps.AutoSize = $true

$numFps = New-Object System.Windows.Forms.NumericUpDown
$numFps.Location = New-Object System.Drawing.Point(725, 25)
$numFps.Size = New-Object System.Drawing.Size(50, 20)
$numFps.Minimum = 1
$numFps.Maximum = 30
$numFps.Value = 5

$lblLimitSeg = New-Object System.Windows.Forms.Label
$lblLimitSeg.Text = "Limit segments (0 = all):"
$lblLimitSeg.Location = New-Object System.Drawing.Point(15, 58)
$lblLimitSeg.AutoSize = $true

$numLimitSeg = New-Object System.Windows.Forms.NumericUpDown
$numLimitSeg.Location = New-Object System.Drawing.Point(160, 55)
$numLimitSeg.Size = New-Object System.Drawing.Size(60, 20)
$numLimitSeg.Minimum = 0
$numLimitSeg.Maximum = 100000
$numLimitSeg.Value = 0

$chkKeepFrames = New-Object System.Windows.Forms.CheckBox
$chkKeepFrames.Text = "Keep extracted frames"
$chkKeepFrames.Location = New-Object System.Drawing.Point(405, 57)
$chkKeepFrames.AutoSize = $true

$chkOverwrite = New-Object System.Windows.Forms.CheckBox
$chkOverwrite.Text = "Create a new version"
$chkOverwrite.Location = New-Object System.Drawing.Point(575, 57)
$chkOverwrite.AutoSize = $true
$toolTip.SetToolTip($chkOverwrite, "When checked, existing outputs are preserved and the next version number is created.")

$chkLlmCorrect = New-Object System.Windows.Forms.CheckBox
$chkLlmCorrect.Text = "Fix subtitle text with local LLM (Ollama)"
$chkLlmCorrect.Location = New-Object System.Drawing.Point(15, 88)
$chkLlmCorrect.AutoSize = $true
$chkLlmCorrect.Checked = $true

$lblLlmModel = New-Object System.Windows.Forms.Label
$lblLlmModel.Text = "Model:"
$lblLlmModel.Location = New-Object System.Drawing.Point(255, 90)
$lblLlmModel.AutoSize = $true

$txtLlmModel = New-Object System.Windows.Forms.TextBox
$txtLlmModel.Location = New-Object System.Drawing.Point(300, 87)
$txtLlmModel.Size = New-Object System.Drawing.Size(110, 20)
$txtLlmModel.Text = "aya-expanse:8b"

$lblLlmHost = New-Object System.Windows.Forms.Label
$lblLlmHost.Text = "Host:"
$lblLlmHost.Location = New-Object System.Drawing.Point(420, 90)
$lblLlmHost.AutoSize = $true

$txtLlmHost = New-Object System.Windows.Forms.TextBox
$txtLlmHost.Location = New-Object System.Drawing.Point(455, 87)
$txtLlmHost.Size = New-Object System.Drawing.Size(150, 20)
$txtLlmHost.Text = "http://localhost:11434"

$lblGlossary = New-Object System.Windows.Forms.Label
$lblGlossary.Text = "Glossary file (optional):"
$lblGlossary.Location = New-Object System.Drawing.Point(15, 118)
$lblGlossary.AutoSize = $true

$txtGlossary = New-Object System.Windows.Forms.TextBox
$txtGlossary.Location = New-Object System.Drawing.Point(160, 115)
$txtGlossary.Size = New-Object System.Drawing.Size(460, 20)

$btnBrowseGlossary = New-Object System.Windows.Forms.Button
$btnBrowseGlossary.Text = "Browse..."
$btnBrowseGlossary.Location = New-Object System.Drawing.Point(625, 113)
$btnBrowseGlossary.Size = New-Object System.Drawing.Size(75, 23)

$btnClearGlossary = New-Object System.Windows.Forms.Button
$btnClearGlossary.Text = "Clear"
$btnClearGlossary.Location = New-Object System.Drawing.Point(705, 113)
$btnClearGlossary.Size = New-Object System.Drawing.Size(60, 23)

$chkReocrFlagged = New-Object System.Windows.Forms.CheckBox
$chkReocrFlagged.Text = "Use GPT4o for flagged lines"
$chkReocrFlagged.Location = New-Object System.Drawing.Point(15, 148)
$chkReocrFlagged.AutoSize = $true

$lblOutputFormat = New-Object System.Windows.Forms.Label
$lblOutputFormat.Text = "Subtitle format:"
$lblOutputFormat.Location = New-Object System.Drawing.Point(420, 150)
$lblOutputFormat.AutoSize = $true

$cmbOutputFormat = New-Object System.Windows.Forms.ComboBox
$cmbOutputFormat.Location = New-Object System.Drawing.Point(510, 146)
$cmbOutputFormat.Size = New-Object System.Drawing.Size(90, 21)
$cmbOutputFormat.DropDownStyle = "DropDownList"
[void]$cmbOutputFormat.Items.Add("SRT")
[void]$cmbOutputFormat.Items.Add("ASS")
$cmbOutputFormat.SelectedItem = "SRT"

$btnSettingsReocr = New-Object System.Windows.Forms.Button
$btnSettingsReocr.Text = "OpenAI Settings"
$btnSettingsReocr.Location = New-Object System.Drawing.Point(220, 145)
$btnSettingsReocr.Size = New-Object System.Drawing.Size(130, 23)

$grpOptions.Controls.AddRange(@(
        $lblEngine, $cmbEngine, $btnSettingsEngine, $btnSuryaSettings, $lblLanguage, $cmbLanguage,
        $lblConsensus, $numConsensus, $lblFps, $numFps,
        $lblLimitSeg, $numLimitSeg, $chkKeepFrames, $chkOverwrite,
        $chkLlmCorrect, $lblLlmModel, $txtLlmModel, $lblLlmHost, $txtLlmHost,
        $chkReocrFlagged, $btnSettingsReocr, $lblOutputFormat, $cmbOutputFormat,
        $lblGlossary, $txtGlossary, $btnBrowseGlossary, $btnClearGlossary
    ))

function Update-OpenAiControlsEnabled {
    $isOpenAiEngine = ((Get-SelectedEngine) -eq "openai")

    # Consensus frames is only meaningful once GPT-4o is in play, whether
    # that's the main engine or just the flagged-line re-OCR pass (which
    # can run alongside any main engine, including the free/offline ones).
    $numConsensus.Enabled = ((Get-SelectedEngine) -ne "tesseract") -or $chkReocrFlagged.Checked

    # When Engine is already openai, every line (flagged or not) was
    # already OCR'd with GPT-4o - a line still flagged after that means
    # GPT-4o itself found it unreadable, so re-running the same model on
    # essentially the same frames adds no real value, just extra API
    # calls. Disable (and uncheck) the option in that case; it's only
    # useful as a targeted upgrade when the main engine is surya/tesseract.
    if ($isOpenAiEngine) {
        $chkReocrFlagged.Checked = $false
        $chkReocrFlagged.Enabled = $false
        $toolTip.SetToolTip($chkReocrFlagged, "Not needed with Engine=openai: every line (including already-flagged ones) was already OCR'd with GPT-4o.")
    }
    else {
        $chkReocrFlagged.Enabled = $true
        $toolTip.SetToolTip($chkReocrFlagged, "")
    }

    # Each "OpenAI Settings" button is only relevant - and only shown -
    # while the feature it sits next to actually needs an API key/model.
    $btnSettingsEngine.Visible = $isOpenAiEngine
    $btnSuryaSettings.Visible = ((Get-SelectedEngine) -eq "surya")
    $btnSettingsReocr.Visible = $chkReocrFlagged.Checked
}
$cmbEngine.Add_SelectedIndexChanged({ Update-OpenAiControlsEnabled })
$cmbOutputFormat.Add_SelectedIndexChanged({ Update-VideoList })
$chkReocrFlagged.Add_CheckedChanged({ Update-OpenAiControlsEnabled })
$btnSettingsEngine.Add_Click({ Show-ApiKeySettingsDialog })
$btnSuryaSettings.Add_Click({ Show-SuryaSettingsDialog })
$btnSettingsReocr.Add_Click({ Show-ApiKeySettingsDialog })
Update-OpenAiControlsEnabled
$chkLlmCorrect.Add_CheckedChanged({
        $txtLlmModel.Enabled = $chkLlmCorrect.Checked
        $txtLlmHost.Enabled = $chkLlmCorrect.Checked
        $txtGlossary.Enabled = $chkLlmCorrect.Checked
        $btnBrowseGlossary.Enabled = $chkLlmCorrect.Checked
        $btnClearGlossary.Enabled = $chkLlmCorrect.Checked
    })

# --- Surya training-data collection (optional) ---------------------------

$grpTraining = New-Object System.Windows.Forms.GroupBox
$grpTraining.Text = "Surya training data (optional)"
$grpTraining.Location = New-Object System.Drawing.Point(10, 580)
$grpTraining.Size = New-Object System.Drawing.Size(785, 75)
$grpTraining.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$chkCollectTrainingData = New-Object System.Windows.Forms.CheckBox
$chkCollectTrainingData.Text = "Collect training data (frames + text) during this run"
$chkCollectTrainingData.Location = New-Object System.Drawing.Point(15, 22)
$chkCollectTrainingData.AutoSize = $true

$lblTrainingDir = New-Object System.Windows.Forms.Label
$lblTrainingDir.Text = "Folder:"
$lblTrainingDir.Location = New-Object System.Drawing.Point(15, 48)
$lblTrainingDir.AutoSize = $true

$txtTrainingDataDir = New-Object System.Windows.Forms.TextBox
$txtTrainingDataDir.Location = New-Object System.Drawing.Point(65, 45)
$txtTrainingDataDir.Size = New-Object System.Drawing.Size(455, 20)
$txtTrainingDataDir.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$btnBrowseTrainingDir = New-Object System.Windows.Forms.Button
$btnBrowseTrainingDir.Text = "Browse..."
$btnBrowseTrainingDir.Location = New-Object System.Drawing.Point(525, 44)
$btnBrowseTrainingDir.Size = New-Object System.Drawing.Size(75, 23)
$btnBrowseTrainingDir.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

$btnBuildDataset = New-Object System.Windows.Forms.Button
$btnBuildDataset.Text = "Build Dataset..."
$btnBuildDataset.Location = New-Object System.Drawing.Point(605, 44)
$btnBuildDataset.Size = New-Object System.Drawing.Size(110, 23)
$btnBuildDataset.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

$btnLearn = New-Object System.Windows.Forms.Button
$btnLearn.Text = "Learn..."
$btnLearn.Location = New-Object System.Drawing.Point(720, 44)
$btnLearn.Size = New-Object System.Drawing.Size(60, 23)
$btnLearn.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right
$toolTip.SetToolTip($btnLearn, "Add reviewed *_learn.srt/.ass files to a versioned training dataset.")

$grpTraining.Controls.AddRange(@(
        $chkCollectTrainingData, $lblTrainingDir, $txtTrainingDataDir,
        $btnBrowseTrainingDir, $btnBuildDataset, $btnLearn
    ))

$btnBrowseTrainingDir.Add_Click({
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        if ($txtTrainingDataDir.Text -and (Test-Path $txtTrainingDataDir.Text)) { $dlg.SelectedPath = $txtTrainingDataDir.Text }
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
            $txtTrainingDataDir.Text = $dlg.SelectedPath
        }
    })

$btnLearn.Add_Click({
        $base = $txtBase.Text.Trim('"').Trim()
        if (-not $base -or -not (Test-Path $base)) {
            [System.Windows.Forms.MessageBox]::Show("Please choose a valid project folder.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        $folders = Get-ProjectFolders -Base $base
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        $picker.Title = "Choose reviewed *_learn.srt or *_learn.ass files"
        $picker.Filter = "Learn subtitle files (*_learn.srt;*_learn.ass)|*_learn.srt;*_learn.ass|SRT learn files (*_learn.srt)|*_learn.srt|ASS learn files (*_learn.ass)|*_learn.ass"
        $picker.Multiselect = $true
        if (Test-Path $folders.Subtitles) { $picker.InitialDirectory = $folders.Subtitles }
        if ($picker.ShowDialog($form) -ne [System.Windows.Forms.DialogResult]::OK) { return }

        $invalidFiles = @($picker.FileNames | Where-Object {
                [System.IO.Path]::GetFileNameWithoutExtension($_) -notmatch '_learn$'
            })
        if ($invalidFiles.Count -gt 0) {
            [System.Windows.Forms.MessageBox]::Show("Every learning subtitle must end in _learn before its extension, for example Episode_learn.ass.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }

        $trainingRoot = $txtTrainingDataDir.Text.Trim()
        if (-not $trainingRoot) { $trainingRoot = Join-Path $base "training_data" }
        New-Item -ItemType Directory -Path $trainingRoot -Force | Out-Null

        $seedDirs = @()
        foreach ($seedName in @("_dataset", "_dataset_from_ass")) {
            $seedPath = Join-Path $trainingRoot $seedName
            if (Test-Path (Join-Path $seedPath "metadata.jsonl")) { $seedDirs += $seedPath }
        }
        if ($global:SuryaDatasetDir -and (Test-Path (Join-Path $global:SuryaDatasetDir "metadata.jsonl"))) {
            $seedDirs += $global:SuryaDatasetDir
        }
        $priorLearnSets = @(Get-ChildItem -LiteralPath $trainingRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^_learned_dataset_v\d+$' } |
            Sort-Object { [int]([regex]::Match($_.Name, 'v(\d+)$').Groups[1].Value) })
        if ($priorLearnSets.Count -gt 0) { $seedDirs += $priorLearnSets[-1].FullName }

        $latestVersion = 0
        foreach ($seed in Get-ChildItem -LiteralPath $trainingRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^_learned_dataset_v(\d+)$' }) {
            $versionMatch = [regex]::Match($seed.Name, '^_learned_dataset_v(\d+)$')
            $latestVersion = [Math]::Max($latestVersion, [int]$versionMatch.Groups[1].Value)
        }
        $datasetOut = Join-Path $trainingRoot ("_learned_dataset_v{0:D3}" -f ($latestVersion + 1))
        $learnScript = Join-Path $ScriptRoot "build_learn_dataset.py"
        $learnArgs = @(
            $learnScript,
            "--subtitle-files"
        ) + @($picker.FileNames) + @(
            "--videos-dir", $folders.Videos,
            "--crops-dir", $folders.Crops,
            "--output-dir", $datasetOut
        )
        foreach ($seedDir in ($seedDirs | Select-Object -Unique)) {
            $learnArgs += @("--seed-dataset", $seedDir)
        }

        $lblStatus.Text = "Adding reviewed subtitles to the training dataset..."
        $form.Enabled = $false
        try {
            $result = & $PythonExe @learnArgs 2>&1
            $exitCode = $LASTEXITCODE
            Append-Log (($result | Out-String).TrimEnd() + "`r`n")
            if ($exitCode -ne 0) {
                [System.Windows.Forms.MessageBox]::Show("Learning dataset build failed (exit code $exitCode). See the main log for details.", "Subtitle OCR Extract", "OK", "Error") | Out-Null
            }
            else {
                $global:SuryaDatasetDir = $datasetOut
                Save-ApiConfig
                [System.Windows.Forms.MessageBox]::Show("Training dataset version created:`n$datasetOut`n`nThe existing E07 examples were carried forward. See the log for the number of new examples added or skipped. Fine-tune Surya to train a checkpoint from this dataset.", "Subtitle OCR Extract", "OK", "Information") | Out-Null
            }
        }
        finally {
            $form.Enabled = $true
            $lblStatus.Text = "Ready."
        }
    })

# --- Run / log ----------------------------------------------------------

$btnRun = New-Object System.Windows.Forms.Button
$btnRun.Text = "Run"
$btnRun.Location = New-Object System.Drawing.Point(10, 665)
$btnRun.Size = New-Object System.Drawing.Size(100, 30)
$btnRun.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnStop = New-Object System.Windows.Forms.Button
$btnStop.Text = "Stop"
$btnStop.Location = New-Object System.Drawing.Point(120, 665)
$btnStop.Size = New-Object System.Drawing.Size(100, 30)
$btnStop.Enabled = $false
$btnStop.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left

$btnClearLog = New-Object System.Windows.Forms.Button
$btnClearLog.Text = "Clear Log"
$btnClearLog.Location = New-Object System.Drawing.Point(695, 665)
$btnClearLog.Size = New-Object System.Drawing.Size(100, 30)
$btnClearLog.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Right

$lblStatus = New-Object System.Windows.Forms.Label
$lblStatus.Text = "Ready."
$lblStatus.Location = New-Object System.Drawing.Point(10, 700)
$lblStatus.Size = New-Object System.Drawing.Size(785, 18)
$lblStatus.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$lblStage = New-Object System.Windows.Forms.Label
$lblStage.Text = ""
$lblStage.Location = New-Object System.Drawing.Point(10, 718)
$lblStage.Size = New-Object System.Drawing.Size(785, 18)
$lblStage.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$progressBatch = New-Object System.Windows.Forms.ProgressBar
$progressBatch.Location = New-Object System.Drawing.Point(10, 739)
$progressBatch.Size = New-Object System.Drawing.Size(785, 18)
$progressBatch.Minimum = 0
$progressBatch.Style = "Continuous"
$progressBatch.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$txtLog = New-Object System.Windows.Forms.TextBox
$txtLog.Location = New-Object System.Drawing.Point(10, 763)
$txtLog.Size = New-Object System.Drawing.Size(785, 130)
$txtLog.Multiline = $true
$txtLog.ScrollBars = "Vertical"
$txtLog.ReadOnly = $true
$txtLog.Font = New-Object System.Drawing.Font("Consolas", 9)
$txtLog.Anchor = [System.Windows.Forms.AnchorStyles]::Top -bor [System.Windows.Forms.AnchorStyles]::Bottom -bor [System.Windows.Forms.AnchorStyles]::Left -bor [System.Windows.Forms.AnchorStyles]::Right

$leftPanel = New-Object System.Windows.Forms.Panel
$leftPanel.Dock = "Fill"
$leftPanel.AutoScroll = $true
$leftPanel.Controls.AddRange(@(
        $lblBase, $txtBase, $btnBrowseBase, $lblHint,
        $lblList, $listVideos,
        $btnRefresh, $btnSelectAll, $btnSelectNone, $btnSelectMissing, $btnPickCrop,
        $grpOutput, $grpOptions, $grpTraining,
        $btnRun, $btnStop, $btnClearLog, $lblStatus, $lblStage, $progressBatch, $txtLog
    ))

$splitMain = New-Object System.Windows.Forms.SplitContainer
$splitMain.Dock = "Fill"
$splitMain.Orientation = [System.Windows.Forms.Orientation]::Vertical
$splitMain.FixedPanel = [System.Windows.Forms.FixedPanel]::Panel1
$splitMain.SplitterWidth = 6
$splitMain.Panel1.Controls.Add($leftPanel)

$editorColumns = New-Object System.Windows.Forms.TableLayoutPanel
$editorColumns.Dock = "Fill"
$editorColumns.ColumnCount = 2
$editorColumns.RowCount = 1
$editorColumns.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
$editorColumns.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
$splitMain.Panel2.Controls.Add($editorColumns)

$generatedPane = New-Object System.Windows.Forms.TableLayoutPanel
$generatedPane.Dock = "Fill"
$generatedPane.ColumnCount = 1
$generatedPane.RowCount = 3
$generatedPane.Padding = New-Object System.Windows.Forms.Padding(5)
[void]$generatedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 30)))
[void]$generatedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 34)))
[void]$generatedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 100)))

$lblGeneratedTitle = New-Object System.Windows.Forms.Label
$lblGeneratedTitle.Text = "Generated subtitle — read-only"
$lblGeneratedTitle.Dock = "Fill"
$lblGeneratedTitle.Font = New-Object System.Drawing.Font($form.Font, [System.Drawing.FontStyle]::Bold)
$lblGeneratedTitle.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
$lblGeneratedPath = New-Object System.Windows.Forms.Label
$lblGeneratedPath.Text = "Select a video to view its subtitle."
$lblGeneratedPath.Dock = "Fill"
$lblGeneratedPath.AutoEllipsis = $true
$lblGeneratedPath.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
$gridGenerated = New-Object System.Windows.Forms.DataGridView
$gridGenerated.Dock = "Fill"
$gridGenerated.ReadOnly = $true
$gridGenerated.AllowUserToAddRows = $false
$gridGenerated.AllowUserToDeleteRows = $false
$gridGenerated.AllowUserToResizeRows = $true
$gridGenerated.RowHeadersVisible = $false
$gridGenerated.SelectionMode = "FullRowSelect"
$gridGenerated.MultiSelect = $false
$gridGenerated.AutoSizeRowsMode = "DisplayedCellsExceptHeaders"
$gridGenerated.DefaultCellStyle.WrapMode = "True"
$gridGenerated.RowTemplate.Height = 62
$gridGenerated.BackgroundColor = [System.Drawing.SystemColors]::Window
$gridGenerated.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "Cue"; HeaderText = "#"; Width = 42; ReadOnly = $true; SortMode = "NotSortable"
        })) | Out-Null
$gridGenerated.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "Start"; HeaderText = "Start"; Width = 86; ReadOnly = $true; SortMode = "NotSortable"
        })) | Out-Null
$gridGenerated.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "End"; HeaderText = "End"; Width = 86; ReadOnly = $true; SortMode = "NotSortable"
        })) | Out-Null
$generatedCaptionColumn = New-Object System.Windows.Forms.DataGridViewTextBoxColumn
$generatedCaptionColumn.Name = "Caption"
$generatedCaptionColumn.HeaderText = "Caption"
$generatedCaptionColumn.ReadOnly = $true
$generatedCaptionColumn.SortMode = "NotSortable"
$generatedCaptionColumn.AutoSizeMode = "Fill"
[void]$gridGenerated.Columns.Add($generatedCaptionColumn)
$generatedPane.Controls.Add($lblGeneratedTitle, 0, 0)
$generatedPane.Controls.Add($lblGeneratedPath, 0, 1)
$generatedPane.Controls.Add($gridGenerated, 0, 2)
[void]$editorColumns.Controls.Add($generatedPane, 0, 0)

$fixedPane = New-Object System.Windows.Forms.TableLayoutPanel
$fixedPane.Dock = "Fill"
$fixedPane.ColumnCount = 1
$fixedPane.RowCount = 3
$fixedPane.Padding = New-Object System.Windows.Forms.Padding(5)
[void]$fixedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 30)))
[void]$fixedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 34)))
[void]$fixedPane.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 100)))

$lblFixedTitle = New-Object System.Windows.Forms.Label
$lblFixedTitle.Text = "_fixed subtitle — editable"
$lblFixedTitle.Dock = "Fill"
$lblFixedTitle.Font = New-Object System.Drawing.Font($form.Font, [System.Drawing.FontStyle]::Bold)
$lblFixedTitle.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
$fixedToolbar = New-Object System.Windows.Forms.FlowLayoutPanel
$fixedToolbar.Dock = "Fill"
$fixedToolbar.WrapContents = $false
$fixedToolbar.AutoScroll = $true
$fixedToolbar.FlowDirection = "LeftToRight"
$lblFixedPath = New-Object System.Windows.Forms.Label
$lblFixedPath.Text = "Select a video to view its fixed subtitle."
$lblFixedPath.AutoEllipsis = $true
$lblFixedPath.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
$lblFixedPath.Width = 180
$btnSaveFixed = New-Object System.Windows.Forms.Button
$btnSaveFixed.Text = "Save"
$btnSaveFixed.Size = New-Object System.Drawing.Size(56, 26)
$btnReloadFixed = New-Object System.Windows.Forms.Button
$btnReloadFixed.Text = "Reload"
$btnReloadFixed.Size = New-Object System.Drawing.Size(64, 26)
$lblFixedStatus = New-Object System.Windows.Forms.Label
$lblFixedStatus.Text = "Edits save only to _fixed."
$lblFixedStatus.AutoEllipsis = $true
$lblFixedStatus.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
$lblFixedStatus.Width = 210
$fixedToolbar.Controls.AddRange(@($lblFixedPath, $btnSaveFixed, $btnReloadFixed, $lblFixedStatus))
$gridFixed = New-Object System.Windows.Forms.DataGridView
$gridFixed.Dock = "Fill"
$gridFixed.ReadOnly = $true
$gridFixed.AllowUserToAddRows = $false
$gridFixed.AllowUserToDeleteRows = $false
$gridFixed.AllowUserToResizeRows = $true
$gridFixed.RowHeadersVisible = $false
$gridFixed.SelectionMode = "FullRowSelect"
$gridFixed.MultiSelect = $false
$gridFixed.AutoSizeRowsMode = "DisplayedCellsExceptHeaders"
$gridFixed.DefaultCellStyle.WrapMode = "True"
$gridFixed.RowTemplate.Height = 62
$gridFixed.BackgroundColor = [System.Drawing.SystemColors]::Window
$gridFixed.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "Cue"; HeaderText = "#"; Width = 42; ReadOnly = $true; SortMode = "NotSortable"
        })) | Out-Null
$gridFixed.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "Start"; HeaderText = "Start"; Width = 86; ReadOnly = $false; SortMode = "NotSortable"
        })) | Out-Null
$gridFixed.Columns.Add((New-Object System.Windows.Forms.DataGridViewTextBoxColumn -Property @{
            Name = "End"; HeaderText = "End"; Width = 86; ReadOnly = $false; SortMode = "NotSortable"
        })) | Out-Null
$fixedCaptionColumn = New-Object System.Windows.Forms.DataGridViewTextBoxColumn
$fixedCaptionColumn.Name = "Caption"
$fixedCaptionColumn.HeaderText = "Caption"
$fixedCaptionColumn.ReadOnly = $false
$fixedCaptionColumn.SortMode = "NotSortable"
$fixedCaptionColumn.AutoSizeMode = "Fill"
[void]$gridFixed.Columns.Add($fixedCaptionColumn)
$fixedPane.Controls.Add($lblFixedTitle, 0, 0)
$fixedPane.Controls.Add($fixedToolbar, 0, 1)
$fixedPane.Controls.Add($gridFixed, 0, 2)
[void]$editorColumns.Controls.Add($fixedPane, 1, 0)

$form.Controls.Add($splitMain)
# ---------------------------------------------------------------------
# Folder helpers
# ---------------------------------------------------------------------

function Get-ProjectFolders {
    param([string]$Base)
    [pscustomobject]@{
        Videos    = Join-Path $Base "videos"
        Crops     = Join-Path $Base "crops"
        Subtitles = Join-Path $Base "subtitles"
        Logs      = Join-Path $Base "logs"
    }
}

function Get-EffectiveOutputFolder {
    param([string]$VideoDir, $Folders)
    if ($radOutputNextTo.Checked) { return $VideoDir }
    if ($radOutputCustom.Checked -and $txtOutputCustom.Text.Trim()) { return $txtOutputCustom.Text.Trim() }
    return $Folders.Subtitles
}

function Get-LatestSubtitleFile {
    param([string]$Folder, [string]$BaseName, [string]$PreferredFormat)
    foreach ($format in @($PreferredFormat, $(if ($PreferredFormat -eq "srt") { "ass" } else { "srt" }))) {
        $pattern = '^' + [regex]::Escape($BaseName) + '_v\d+\.' + [regex]::Escape($format) + '$'
        $versions = @(Get-ChildItem -LiteralPath $Folder -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match $pattern } |
            Sort-Object { [int]([regex]::Match($_.BaseName, '_v(\d+)$').Groups[1].Value) })
        if ($versions.Count -gt 0) { return $versions[-1] }
        $legacy = Join-Path $Folder "$BaseName.$format"
        if (Test-Path -LiteralPath $legacy) { return Get-Item -LiteralPath $legacy }
    }
    return $null
}

function Get-NextVersionedFolder {
    param([string]$ParentFolder, [string]$BaseName)
    $pattern = '^' + [regex]::Escape($BaseName) + '_v(\d+)$'
    $versions = @(Get-ChildItem -LiteralPath $ParentFolder -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $pattern } |
        Sort-Object { [int]([regex]::Match($_.Name, $pattern).Groups[1].Value) })
    $next = 1
    if ($versions.Count -gt 0) {
        $latest = [regex]::Match($versions[-1].Name, $pattern)
        $next = [int]$latest.Groups[1].Value + 1
    }
    return Join-Path $ParentFolder ("{0}_v{1:D3}" -f $BaseName, $next)
}

$script:SubtitleEditorScript = Join-Path $ScriptRoot "subtitle_editor_io.py"
$script:editorGeneratedPath = $null
$script:editorFixedPath = $null
$script:editorGeneratedFingerprint = $null
$script:lastFixedHash = $null
$script:externalChangeHash = $null
$script:promptedExternalChangeHash = $null
$script:fixedExternalConflict = $false
$script:editorLoaded = $false
$script:editorUpdateInProgress = $false
$script:updatingVideoList = $false
$script:runOutputPaths = @{}
$script:lastEditorError = $null

function Invoke-SubtitleEditorIo {
    param([string[]]$Arguments)
    $result = & $PythonExe $script:SubtitleEditorScript @Arguments 2>&1
    $exitCode = $LASTEXITCODE
    $json = ($result | Out-String).Trim()
    if ($exitCode -ne 0) {
        throw "Subtitle editor helper failed: $json"
    }
    if (-not $json) {
        throw "Subtitle editor helper returned no data."
    }
    return $json | ConvertFrom-Json
}

function Get-EditorPathFingerprint {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return "" }
    $file = Get-Item -LiteralPath $Path
    return "$($file.Length)|$($file.LastWriteTimeUtc.Ticks)"
}

function Get-EditorFileHash {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return "" }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}

function Get-LatestEditorOutputPath {
    param([string]$Folder, [string]$BaseName, [string]$Format)
    if (-not (Test-Path -LiteralPath $Folder -PathType Container)) { return $null }
    $pattern = '^' + [regex]::Escape($BaseName) + '_v\d+\.' + [regex]::Escape($Format) + '$'
    $versions = @(Get-ChildItem -LiteralPath $Folder -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $pattern } |
        Sort-Object { [int]([regex]::Match($_.BaseName, '_v(\d+)$').Groups[1].Value) })
    if ($versions.Count -gt 0) { return $versions[-1].FullName }
    $legacy = Join-Path $Folder "$BaseName.$Format"
    if (Test-Path -LiteralPath $legacy -PathType Leaf) { return $legacy }
    return $null
}

function Get-NextEditorOutputPath {
    param([string]$Folder, [string]$BaseName, [string]$Format)
    $pattern = '^' + [regex]::Escape($BaseName) + '_v(\d+)\.' + [regex]::Escape($Format) + '$'
    $latest = @(Get-ChildItem -LiteralPath $Folder -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $pattern } |
        Sort-Object { [int]([regex]::Match($_.Name, $pattern).Groups[1].Value) })
    $next = 1
    if ($latest.Count -gt 0) {
        $next = [int]([regex]::Match($latest[-1].Name, $pattern).Groups[1].Value) + 1
    }
    return Join-Path $Folder ("{0}_v{1:D3}.{2}" -f $BaseName, $next, $Format)
}

function Get-EditorGeneratedPathForVideo {
    param($VideoItem)
    if (-not $VideoItem) { return $null }
    $videoPath = [string]$VideoItem.Tag
    if (-not $videoPath) { return $null }
    if ($script:runOutputPaths.ContainsKey($VideoItem.Text)) {
        return $script:runOutputPaths[$VideoItem.Text]
    }
    $base = $txtBase.Text.Trim('"').Trim()
    if (-not $base) { return $null }
    $folders = Get-ProjectFolders -Base $base
    $outputFolder = Get-EffectiveOutputFolder -VideoDir (Split-Path -Parent $videoPath) -Folders $folders
    $format = ([string]$cmbOutputFormat.SelectedItem).ToLowerInvariant()
    $baseName = [IO.Path]::GetFileNameWithoutExtension($videoPath)
    $outputPath = Get-LatestEditorOutputPath -Folder $outputFolder -BaseName $baseName -Format $format
    if ($outputPath) { return $outputPath }

    $subtitleFile = Get-LatestSubtitleFile -Folder $outputFolder -BaseName $baseName -PreferredFormat $format
    if ($subtitleFile) { return $subtitleFile.FullName }
    return $null
}

function Set-SubtitleGridEntries {
    param(
        [System.Windows.Forms.DataGridView]$Grid,
        [object[]]$Entries
    )
    $topRow = 0
    if ($Grid.Rows.Count -gt 0 -and $Grid.IsHandleCreated) {
        $topRow = [Math]::Max(0, $Grid.FirstDisplayedScrollingRowIndex)
    }
    $Grid.SuspendLayout()
    try {
        $Grid.Rows.Clear()
        for ($i = 0; $i -lt $Entries.Count; $i++) {
            $entry = $Entries[$i]
            [void]$Grid.Rows.Add(
                ($i + 1),
                [string]$entry.start,
                [string]$entry.end,
                [string]$entry.text
            )
        }
        if ($Grid.Rows.Count -gt 0 -and $Grid.IsHandleCreated) {
            $Grid.FirstDisplayedScrollingRowIndex = [Math]::Min($topRow, $Grid.Rows.Count - 1)
        }
    }
    finally {
        $Grid.ResumeLayout()
    }
}

function Get-FixedGridEntries {
    $entries = @()
    foreach ($row in $gridFixed.Rows) {
        $entries += [pscustomobject]@{
            start = [string]$row.Cells["Start"].Value
            end   = [string]$row.Cells["End"].Value
            text  = [string]$row.Cells["Caption"].Value
        }
    }
    return ,$entries
}

function Update-SubtitleEditor {
    if ($script:editorUpdateInProgress) { return }
    $script:editorUpdateInProgress = $true
    try {
        $selectedVideo = $null
        if ($listVideos.SelectedItems.Count -gt 0) { $selectedVideo = $listVideos.SelectedItems[0] }
        if (-not $selectedVideo) {
            $script:editorGeneratedPath = $null
            $script:editorFixedPath = $null
            $script:editorGeneratedFingerprint = $null
            $script:lastFixedHash = $null
            $script:externalChangeHash = $null
            $script:promptedExternalChangeHash = $null
            $script:fixedExternalConflict = $false
            $script:editorLoaded = $false
            $gridFixed.ReadOnly = $true
            $lblGeneratedPath.Text = "Select a video to view its subtitle."
            $lblFixedPath.Text = "Select a video to view its fixed subtitle."
            $lblFixedStatus.Text = "No video selected."
            Set-SubtitleGridEntries -Grid $gridGenerated -Entries @()
            Set-SubtitleGridEntries -Grid $gridFixed -Entries @()
            $btnSaveFixed.Enabled = $false
            $btnReloadFixed.Enabled = $false
            return
        }

        $generatedPath = Get-EditorGeneratedPathForVideo -VideoItem $selectedVideo
        $fixedPath = $null
        if ($generatedPath) {
            $file = Get-Item -LiteralPath $generatedPath -ErrorAction SilentlyContinue
            if ($file) {
                $fixedPath = Join-Path $file.DirectoryName ($file.BaseName + "_fixed" + $file.Extension)
            }
        }

        if ($generatedPath -ne $script:editorGeneratedPath) {
            $script:editorGeneratedPath = $generatedPath
            $script:editorFixedPath = $fixedPath
            $script:editorGeneratedFingerprint = $null
            $script:lastFixedHash = $null
            $script:externalChangeHash = $null
            $script:promptedExternalChangeHash = $null
            $script:fixedExternalConflict = $false
            $script:editorLoaded = $false
            $gridFixed.ReadOnly = $true
            Set-SubtitleGridEntries -Grid $gridGenerated -Entries @()
            Set-SubtitleGridEntries -Grid $gridFixed -Entries @()
        }

        if (-not $generatedPath) {
            $lblGeneratedPath.Text = "No subtitle output yet for $($selectedVideo.Text)."
            $lblFixedPath.Text = ""
            $lblFixedStatus.Text = "Run OCR to create the subtitle."
            $btnSaveFixed.Enabled = $false
            $btnReloadFixed.Enabled = $false
            return
        }

        $lblGeneratedPath.Text = $generatedPath
        if ($fixedPath) { $lblFixedPath.Text = $fixedPath }
        else { $lblFixedPath.Text = "The _fixed file will be created when OCR output appears." }

        if (-not (Test-Path -LiteralPath $generatedPath -PathType Leaf)) {
            $lblFixedStatus.Text = "Waiting for OCR output..."
            $btnSaveFixed.Enabled = $false
            $btnReloadFixed.Enabled = $false
            return
        }
        if ($gridFixed.IsCurrentCellInEditMode) { return }

        $fingerprint = Get-EditorPathFingerprint -Path $generatedPath
        if (-not $script:editorLoaded -or $fingerprint -ne $script:editorGeneratedFingerprint) {
            $generatedDoc = Invoke-SubtitleEditorIo -Arguments @("read", $generatedPath)
            $script:editorFixedPath = $fixedPath
            $syncResult = Invoke-SubtitleEditorIo -Arguments @("sync", $generatedPath, $fixedPath)
            $script:lastFixedHash = Get-EditorFileHash -Path $fixedPath
            $script:externalChangeHash = $null
            $script:promptedExternalChangeHash = $null
            $script:fixedExternalConflict = $false
            $script:editorGeneratedFingerprint = $fingerprint
            $script:editorLoaded = $true
            $gridFixed.ReadOnly = $false
            Set-SubtitleGridEntries -Grid $gridGenerated -Entries @($generatedDoc.entries)
            Set-SubtitleGridEntries -Grid $gridFixed -Entries @($syncResult.entries)
            $lblFixedPath.Text = $fixedPath
            if ($syncResult.created) {
                $lblFixedStatus.Text = "Created from OCR output. Edit and save only in this _fixed pane."
            }
            elseif ([int]$syncResult.added -gt 0) {
                $lblFixedStatus.Text = "Added $($syncResult.added) new cue(s); existing _fixed edits were preserved."
            }
            else {
                $lblFixedStatus.Text = "Edits are saved only to the _fixed file."
            }
            $btnSaveFixed.Enabled = $true
            $btnReloadFixed.Enabled = $true
        }
        elseif ($script:editorFixedPath -and (Test-Path -LiteralPath $script:editorFixedPath -PathType Leaf)) {
            $diskHash = Get-EditorFileHash -Path $script:editorFixedPath
            if ($script:lastFixedHash -and $diskHash -ne $script:lastFixedHash) {
                $script:fixedExternalConflict = $true
                $script:externalChangeHash = $diskHash
                if ($script:promptedExternalChangeHash -eq $diskHash) {
                    $lblFixedStatus.Text = "External changes not loaded. Use Reload to review them."
                }
                else {
                    $lblFixedStatus.Text = "External _fixed changes detected; return to this window to reload."
                }
            }
        }
    }
    catch {
        $message = $_.Exception.Message
        if ($message -ne $script:lastEditorError) {
            Append-Log ("Subtitle editor: $message`r`n")
            $script:lastEditorError = $message
        }
        $lblFixedStatus.Text = "Subtitle editor could not refresh; see the log."
    }
    finally {
        $script:editorUpdateInProgress = $false
    }
}

function Save-EditorFixed {
    if ($script:savingFixed) { return }
    if (-not $script:editorFixedPath -or -not (Test-Path -LiteralPath $script:editorFixedPath -PathType Leaf)) {
        [System.Windows.Forms.MessageBox]::Show("There is no _fixed subtitle file to save yet.", "Subtitle OCR Extract", "OK", "Information") | Out-Null
        return
    }
    $script:savingFixed = $true
    $tempPath = $null
    try {
        if ($gridFixed.IsCurrentCellInEditMode) { [void]$gridFixed.EndEdit() }
        $currentHash = Get-EditorFileHash -Path $script:editorFixedPath
        if (($script:fixedExternalConflict -or ($script:lastFixedHash -and $currentHash -ne $script:lastFixedHash))) {
            $choice = [System.Windows.Forms.MessageBox]::Show(
                "The _fixed file has changed outside this window. Saving now will replace those disk changes with the current editor contents. Continue?",
                "External _fixed changes",
                [System.Windows.Forms.MessageBoxButtons]::YesNo,
                [System.Windows.Forms.MessageBoxIcon]::Warning
            )
            if ($choice -ne [System.Windows.Forms.DialogResult]::Yes) {
                $script:fixedExternalConflict = $true
                return
            }
        }

        $entries = Get-FixedGridEntries
        $tempPath = [IO.Path]::GetTempFileName()
        $json = ConvertTo-Json -InputObject @($entries) -Depth 5
        [IO.File]::WriteAllText($tempPath, $json, (New-Object System.Text.UTF8Encoding($false)))
        [void](Invoke-SubtitleEditorIo -Arguments @(
                "write", $script:editorFixedPath, $tempPath, "--expected-sha256", $currentHash
            ))
        $script:lastFixedHash = Get-EditorFileHash -Path $script:editorFixedPath
        $script:externalChangeHash = $null
        $script:promptedExternalChangeHash = $null
        $script:fixedExternalConflict = $false
        $script:lastEditorError = $null
        $lblFixedStatus.Text = "Saved to the _fixed file."
    }
    catch {
        $lblFixedStatus.Text = "Save failed; see the error message."
        [System.Windows.Forms.MessageBox]::Show(
            "Could not save the _fixed subtitle:`r`n$($_.Exception.Message)",
            "Subtitle OCR Extract",
            "OK",
            "Error"
        ) | Out-Null
    }
    finally {
        if ($tempPath) { Remove-Item -LiteralPath $tempPath -Force -ErrorAction SilentlyContinue }
        $script:savingFixed = $false
    }
}

function Reload-EditorFixed {
    if (-not $script:editorFixedPath -or -not (Test-Path -LiteralPath $script:editorFixedPath -PathType Leaf)) {
        return
    }
    $script:savingFixed = $true
    try {
        if ($gridFixed.IsCurrentCellInEditMode) { [void]$gridFixed.EndEdit() }
        try {
            $readHash = Get-EditorFileHash -Path $script:editorFixedPath
            $document = Invoke-SubtitleEditorIo -Arguments @("read", $script:editorFixedPath)
            if ((Get-EditorFileHash -Path $script:editorFixedPath) -ne $readHash) {
                throw "_fixed subtitle changed while it was being reloaded; retry."
            }
            Set-SubtitleGridEntries -Grid $gridFixed -Entries @($document.entries)
            $script:lastFixedHash = $readHash
            $script:externalChangeHash = $null
            $script:promptedExternalChangeHash = $null
            $script:fixedExternalConflict = $false
            $lblFixedStatus.Text = "Reloaded _fixed file from disk."
            Update-SubtitleEditor
        }
        catch {
            [System.Windows.Forms.MessageBox]::Show(
                "Could not reload the _fixed subtitle:`r`n$($_.Exception.Message)",
                "Subtitle OCR Extract",
                "OK",
                "Error"
            ) | Out-Null
        }
    }
    finally {
        $script:savingFixed = $false
    }
}

function Check-ExternalFixedChange {
    if (-not $script:editorFixedPath -or -not (Test-Path -LiteralPath $script:editorFixedPath -PathType Leaf)) { return }
    try {
        $currentHash = Get-EditorFileHash -Path $script:editorFixedPath
    }
    catch {
        $message = "Could not check the _fixed file for external changes: $($_.Exception.Message)"
        if ($message -ne $script:lastEditorError) {
            Append-Log ("Subtitle editor: $message`r`n")
            $script:lastEditorError = $message
        }
        $lblFixedStatus.Text = "Could not check for external changes; see the log."
        return
    }
    if (-not $script:lastFixedHash) { return }
    if ($currentHash -eq $script:lastFixedHash) {
        $script:fixedExternalConflict = $false
        $script:externalChangeHash = $null
        $script:promptedExternalChangeHash = $null
        return
    }

    $script:fixedExternalConflict = $true
    $script:externalChangeHash = $currentHash
    if ($script:promptedExternalChangeHash -eq $currentHash) { return }
    $choice = [System.Windows.Forms.MessageBox]::Show(
        "The _fixed subtitle changed outside the OCR app. Reload it now?",
        "External subtitle change",
        [System.Windows.Forms.MessageBoxButtons]::YesNo,
        [System.Windows.Forms.MessageBoxIcon]::Question
    )
    if ($choice -eq [System.Windows.Forms.DialogResult]::Yes) {
        Reload-EditorFixed
    }
    else {
        $script:promptedExternalChangeHash = $currentHash
        $lblFixedStatus.Text = "External changes not loaded. Use Reload to review them."
    }
}

function Set-EditorVideoByName {
    param([string]$VideoName)
    if (-not $VideoName -or $script:updatingVideoList) { return }
    foreach ($item in $listVideos.Items) {
        if ($item.Text -eq $VideoName) {
            if (-not $item.Selected) {
                $item.Selected = $true
                $item.EnsureVisible()
            }
            return
        }
    }
}

function Update-VideoList {
    $script:runOutputPaths = @{}
    $previousSelection = $null
    if ($listVideos.SelectedItems.Count -gt 0) { $previousSelection = $listVideos.SelectedItems[0].Text }
    $script:updatingVideoList = $true
    $listVideos.BeginUpdate()
    try {
        $listVideos.Items.Clear()
        $base = $txtBase.Text.Trim('"').Trim()
        if ($base -and (Test-Path $base)) {
            $folders = Get-ProjectFolders -Base $base
            if (-not $txtTrainingDataDir.Text.Trim()) {
                $txtTrainingDataDir.Text = Join-Path $base "training_data"
            }
            if (Test-Path $folders.Videos) {
                $videos = Get-ChildItem -Path $folders.Videos -File |
                    Where-Object { $VideoExtensions -contains $_.Extension.ToLower() } |
                    Sort-Object Name

                foreach ($v in $videos) {
                    $hasCrop = Test-Path (Join-Path $folders.Crops "$($v.BaseName).txt")
                    $outFolder = Get-EffectiveOutputFolder -VideoDir $v.DirectoryName -Folders $folders
                    $format = ([string]$cmbOutputFormat.SelectedItem).ToLowerInvariant()
                    $versionPattern = '^' + [regex]::Escape($v.BaseName) + '_v\d+\.' + [regex]::Escape($format) + '$'
                    $hasSubtitle = (Test-Path -LiteralPath (Join-Path $outFolder "$($v.BaseName).$format")) -or
                        (@(Get-ChildItem -LiteralPath $outFolder -File -ErrorAction SilentlyContinue |
                            Where-Object { $_.Name -match $versionPattern }).Count -gt 0)
                    $hasLog = Test-Path (Join-Path $folders.Logs "$($v.BaseName).log")

                    $item = New-Object System.Windows.Forms.ListViewItem($v.Name)
                    $item.SubItems.Add($(if ($hasCrop) { "Yes" } else { "No" })) | Out-Null
                    $item.SubItems.Add($(if ($hasSubtitle) { "Yes" } else { "No" })) | Out-Null
                    $item.SubItems.Add($(if ($hasLog) { "Yes" } else { "No" })) | Out-Null
                    $item.Tag = $v.FullName
                    $item.Checked = -not $hasSubtitle
                    $listVideos.Items.Add($item) | Out-Null
                }
            }
        }
    }
    finally {
        $listVideos.EndUpdate()
        $script:updatingVideoList = $false
    }
    $selection = $null
    if ($previousSelection) {
        foreach ($item in $listVideos.Items) {
            if ($item.Text -eq $previousSelection) { $selection = $item; break }
        }
    }
    if (-not $selection -and $listVideos.Items.Count -gt 0) { $selection = $listVideos.Items[0] }
    if ($selection) { $selection.Selected = $true }
    Update-SubtitleEditor
}

$btnBrowseBase.Add_Click({
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        if ($txtBase.Text -and (Test-Path $txtBase.Text)) { $dlg.SelectedPath = $txtBase.Text }
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
            $txtBase.Text = $dlg.SelectedPath
            Update-VideoList
        }
    })
$btnRefresh.Add_Click({ Update-VideoList })
$btnSelectAll.Add_Click({ foreach ($i in $listVideos.Items) { $i.Checked = $true } })
$btnSelectNone.Add_Click({ foreach ($i in $listVideos.Items) { $i.Checked = $false } })
$btnSelectMissing.Add_Click({
        foreach ($i in $listVideos.Items) { $i.Checked = ($i.SubItems[2].Text -eq "No") }
    })
$listVideos.Add_SelectedIndexChanged({
        if (-not $script:updatingVideoList) { Update-SubtitleEditor }
    })
$btnSaveFixed.Add_Click({ Save-EditorFixed })
$btnReloadFixed.Add_Click({ Reload-EditorFixed })
$gridFixed.Add_CellEndEdit({
        if (-not $script:savingFixed) {
            Save-EditorFixed
        }
    })

$btnBrowseGlossary.Add_Click({
        $dlg = New-Object System.Windows.Forms.OpenFileDialog
        $dlg.Filter = "Text files (*.txt)|*.txt|All files (*.*)|*.*"
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
            $txtGlossary.Text = $dlg.FileName
        }
    })
$btnClearGlossary.Add_Click({ $txtGlossary.Text = "" })

$btnPickCrop.Add_Click({
        $base = $txtBase.Text.Trim('"').Trim()
        if (-not $base -or -not (Test-Path $base)) {
            [System.Windows.Forms.MessageBox]::Show("Please choose a valid project folder.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        $folders = Get-ProjectFolders -Base $base
        New-Item -ItemType Directory -Path $folders.Crops -Force | Out-Null

        $checked = @($listVideos.Items | Where-Object { $_.Checked })
        if ($checked.Count -eq 0) {
            [System.Windows.Forms.MessageBox]::Show("Check at least one video first.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }

        $form.Enabled = $false
        try {
            foreach ($item in $checked) {
                $videoPath = $item.Tag
                $base_name = [System.IO.Path]::GetFileNameWithoutExtension($videoPath)
                $cropFile = Join-Path $folders.Crops "$base_name.txt"
                $lblStatus.Text = "Picking crop for: $($item.Text) ..."
                $form.Refresh()
                & $PythonExe $CropScript $videoPath --out $cropFile
            }
        }
        finally {
            $form.Enabled = $true
            $lblStatus.Text = "Ready."
            Update-VideoList
        }
    })

# ---------------------------------------------------------------------
# Settings dialog: OpenAI API key + OpenAI model, shared by Engine=openai
# and the "Use GPT4o for flagged lines" checkbox. Reachable via a
# "Settings" button next to the Engine dropdown and next to the checkbox.
# ---------------------------------------------------------------------

function Show-ApiKeySettingsDialog {
    # Re-read the saved key/model from disk every time the dialog opens,
    # instead of trusting in-memory state - guarantees the field reflects
    # what is actually persisted in config.json.
    Load-ApiConfig

    $dlg = New-Object System.Windows.Forms.Form
    $dlg.Text = "OpenAI Settings"
    $dlg.Size = New-Object System.Drawing.Size(460, 225)
    $dlg.FormBorderStyle = "FixedDialog"
    $dlg.StartPosition = "CenterParent"
    $dlg.MaximizeBox = $false
    $dlg.MinimizeBox = $false

    $grpKey = New-Object System.Windows.Forms.GroupBox
    $grpKey.Text = "OpenAI settings (used by Engine=openai and 'Use GPT4o for flagged lines')"
    $grpKey.Location = New-Object System.Drawing.Point(10, 10)
    $grpKey.Size = New-Object System.Drawing.Size(425, 150)

    $lblKey = New-Object System.Windows.Forms.Label
    $lblKey.Text = "API key:"
    $lblKey.Location = New-Object System.Drawing.Point(15, 25)
    $lblKey.AutoSize = $true

    $txtKey = New-Object System.Windows.Forms.TextBox
    $txtKey.Location = New-Object System.Drawing.Point(80, 22)
    $txtKey.Size = New-Object System.Drawing.Size(220, 20)
    $txtKey.PasswordChar = '*'
    # Show the real saved key directly (masked by PasswordChar unless "Show"
    # is checked), or the literal text "no key" when none is saved yet.
    $txtKey.Text = if ($global:OpenAiApiKey) { $global:OpenAiApiKey } else { "no key" }

    $chkShowKey = New-Object System.Windows.Forms.CheckBox
    $chkShowKey.Text = "Show"
    $chkShowKey.Location = New-Object System.Drawing.Point(310, 24)
    $chkShowKey.AutoSize = $true
    $chkShowKey.Add_CheckedChanged({ $txtKey.PasswordChar = if ($chkShowKey.Checked) { [char]0 } else { '*' } }.GetNewClosure())

    $lblModel = New-Object System.Windows.Forms.Label
    $lblModel.Text = "Model:"
    $lblModel.Location = New-Object System.Drawing.Point(15, 55)
    $lblModel.AutoSize = $true

    $txtModel = New-Object System.Windows.Forms.TextBox
    $txtModel.Location = New-Object System.Drawing.Point(80, 52)
    $txtModel.Size = New-Object System.Drawing.Size(220, 20)
    $txtModel.Text = $global:OpenAiModel

    $btnTestKey = New-Object System.Windows.Forms.Button
    $btnTestKey.Text = "Test Key"
    $btnTestKey.Location = New-Object System.Drawing.Point(15, 85)
    $btnTestKey.Size = New-Object System.Drawing.Size(90, 25)

    $btnSaveKey = New-Object System.Windows.Forms.Button
    $btnSaveKey.Text = "Save"
    $btnSaveKey.Location = New-Object System.Drawing.Point(115, 85)
    $btnSaveKey.Size = New-Object System.Drawing.Size(90, 25)

    $lblKeyStatus = New-Object System.Windows.Forms.Label
    $lblKeyStatus.Text = if ($global:OpenAiApiKey) { "A key is saved." } else { "No key saved yet." }
    $lblKeyStatus.Location = New-Object System.Drawing.Point(215, 90)
    $lblKeyStatus.Size = New-Object System.Drawing.Size(200, 40)
    $lblKeyStatus.AutoEllipsis = $true

    $grpKey.Controls.AddRange(@($lblKey, $txtKey, $chkShowKey, $lblModel, $txtModel, $btnTestKey, $btnSaveKey, $lblKeyStatus))

    $btnTestKey.Add_Click({
            $key = $txtKey.Text.Trim()
            if (-not $key -or $key -eq "no key") {
                $lblKeyStatus.Text = "Enter a key first."
                return
            }
            $btnTestKey.Enabled = $false
            $lblKeyStatus.Text = "Testing..."
            $dlg.Refresh()
            try {
                $resp = Invoke-WebRequest -Uri "https://api.openai.com/v1/models" `
                    -Headers @{ Authorization = "Bearer $key" } -UseBasicParsing -TimeoutSec 15
                $lblKeyStatus.Text = "Key works (HTTP $($resp.StatusCode))."
            }
            catch {
                $lblKeyStatus.Text = "Key test failed: $($_.Exception.Message)"
            }
            finally {
                $btnTestKey.Enabled = $true
            }
        }.GetNewClosure())

    # NOTE: this handler deliberately inlines the config save (instead of
    # calling the Save-ApiConfig/Load-ApiConfig functions defined earlier in
    # this file) and skips the shared $toolTip object. Functions and other
    # variables from outside this dialog function have proven unreliable to
    # reach from inside a button handler wrapped in .GetNewClosure() (needed
    # here so the handler can see $txtKey/$txtModel/etc.) - only variables
    # local to Show-ApiKeySettingsDialog itself (like $txtKey) and $global:
    # variables are reliably visible inside it.
    $btnSaveKey.Add_Click({
            $key = $txtKey.Text.Trim()
            $global:OpenAiApiKey = if ($key -eq "no key") { "" } else { $key }
            $global:OpenAiModel = $txtModel.Text.Trim()
            if (-not $global:OpenAiModel) { $global:OpenAiModel = "gpt-4o" }

            New-Item -ItemType Directory -Path $global:ConfigDir -Force | Out-Null
            @{
                OpenAiApiKey = $global:OpenAiApiKey
                OpenAiModel = $global:OpenAiModel
                SuryaCheckpoint = $global:SuryaCheckpoint
                SuryaInteractiveReview = $global:SuryaInteractiveReview
                SuryaDatasetDir = $global:SuryaDatasetDir
            } | ConvertTo-Json | Set-Content -Path $global:ConfigFile -Encoding utf8
            if ($global:OpenAiApiKey) { $env:OPENAI_API_KEY = $global:OpenAiApiKey }

            if ($global:OpenAiApiKey) {
                $lblKeyStatus.Text = "Saved."
            }
            else {
                $txtKey.Text = "no key"
                $lblKeyStatus.Text = "Key cleared."
            }
        }.GetNewClosure())

    $dlg.Controls.Add($grpKey)
    [void]$dlg.ShowDialog($form)
}

function Show-SuryaSettingsDialog {
    $dlg = New-Object System.Windows.Forms.Form
    $dlg.Text = "Surya Settings"
    $dlg.Size = New-Object System.Drawing.Size(660, 465)
    $dlg.MinimumSize = $dlg.Size
    $dlg.MaximumSize = $dlg.Size
    $dlg.FormBorderStyle = "FixedDialog"
    $dlg.StartPosition = "CenterParent"
    $dlg.MaximizeBox = $false
    $dlg.MinimizeBox = $false

    $chkInteractiveReview = New-Object System.Windows.Forms.CheckBox
    $chkInteractiveReview.Text = "Open a frame review window for uncertain OCR lines"
    $chkInteractiveReview.Location = New-Object System.Drawing.Point(15, 15)
    $chkInteractiveReview.AutoSize = $true
    $chkInteractiveReview.Checked = $global:SuryaInteractiveReview

    $lblCheckpoint = New-Object System.Windows.Forms.Label
    $lblCheckpoint.Text = "Custom Surya checkpoint (blank uses the stock model):"
    $lblCheckpoint.Location = New-Object System.Drawing.Point(15, 48)
    $lblCheckpoint.AutoSize = $true

    $txtCheckpoint = New-Object System.Windows.Forms.TextBox
    $txtCheckpoint.Location = New-Object System.Drawing.Point(15, 72)
    $txtCheckpoint.Size = New-Object System.Drawing.Size(525, 20)
    $txtCheckpoint.Text = $global:SuryaCheckpoint

    $btnBrowseCheckpoint = New-Object System.Windows.Forms.Button
    $btnBrowseCheckpoint.Text = "Browse..."
    $btnBrowseCheckpoint.Location = New-Object System.Drawing.Point(550, 70)
    $btnBrowseCheckpoint.Size = New-Object System.Drawing.Size(85, 24)

    $lblDataset = New-Object System.Windows.Forms.Label
    $lblDataset.Text = "Training dataset folder (imagefolder format):"
    $lblDataset.Location = New-Object System.Drawing.Point(15, 108)
    $lblDataset.AutoSize = $true

    $txtDataset = New-Object System.Windows.Forms.TextBox
    $txtDataset.Location = New-Object System.Drawing.Point(15, 132)
    $txtDataset.Size = New-Object System.Drawing.Size(525, 20)
    $txtDataset.Text = $global:SuryaDatasetDir

    $btnBrowseDataset = New-Object System.Windows.Forms.Button
    $btnBrowseDataset.Text = "Browse..."
    $btnBrowseDataset.Location = New-Object System.Drawing.Point(550, 130)
    $btnBrowseDataset.Size = New-Object System.Drawing.Size(85, 24)

    $lblTraining = New-Object System.Windows.Forms.Label
    $lblTraining.Text = "Fine-tuning parameters:"
    $lblTraining.Location = New-Object System.Drawing.Point(15, 172)
    $lblTraining.AutoSize = $true

    $lblEpochs = New-Object System.Windows.Forms.Label
    $lblEpochs.Text = "Epochs:"
    $lblEpochs.Location = New-Object System.Drawing.Point(15, 202)
    $lblEpochs.AutoSize = $true
    $numEpochs = New-Object System.Windows.Forms.NumericUpDown
    $numEpochs.Location = New-Object System.Drawing.Point(75, 199)
    $numEpochs.Size = New-Object System.Drawing.Size(65, 20)
    $numEpochs.DecimalPlaces = 1
    $numEpochs.Minimum = 0.5
    $numEpochs.Maximum = 100
    $numEpochs.Increment = 0.5
    $numEpochs.Value = 3

    $lblBatch = New-Object System.Windows.Forms.Label
    $lblBatch.Text = "Batch:"
    $lblBatch.Location = New-Object System.Drawing.Point(160, 202)
    $lblBatch.AutoSize = $true
    $numBatch = New-Object System.Windows.Forms.NumericUpDown
    $numBatch.Location = New-Object System.Drawing.Point(210, 199)
    $numBatch.Size = New-Object System.Drawing.Size(55, 20)
    $numBatch.Minimum = 1
    $numBatch.Maximum = 64
    $numBatch.Value = 1

    $lblAccumulation = New-Object System.Windows.Forms.Label
    $lblAccumulation.Text = "Gradient accumulation:"
    $lblAccumulation.Location = New-Object System.Drawing.Point(285, 202)
    $lblAccumulation.AutoSize = $true
    $numAccumulation = New-Object System.Windows.Forms.NumericUpDown
    $numAccumulation.Location = New-Object System.Drawing.Point(435, 199)
    $numAccumulation.Size = New-Object System.Drawing.Size(55, 20)
    $numAccumulation.Minimum = 1
    $numAccumulation.Maximum = 128
    $numAccumulation.Value = 4

    $lblLearningRate = New-Object System.Windows.Forms.Label
    $lblLearningRate.Text = "Learning rate:"
    $lblLearningRate.Location = New-Object System.Drawing.Point(15, 237)
    $lblLearningRate.AutoSize = $true
    $numLearningRate = New-Object System.Windows.Forms.NumericUpDown
    $numLearningRate.Location = New-Object System.Drawing.Point(105, 234)
    $numLearningRate.Size = New-Object System.Drawing.Size(100, 20)
    $numLearningRate.DecimalPlaces = 6
    $numLearningRate.Minimum = 0.000001
    $numLearningRate.Maximum = 0.01
    $numLearningRate.Increment = 0.000001
    $numLearningRate.Value = 0.00001

    $btnBuildAss = New-Object System.Windows.Forms.Button
    $btnBuildAss.Text = "Build Dataset from ASS..."
    $btnBuildAss.Location = New-Object System.Drawing.Point(15, 285)
    $btnBuildAss.Size = New-Object System.Drawing.Size(190, 28)

    $btnFineTune = New-Object System.Windows.Forms.Button
    $btnFineTune.Text = "Fine-tune Surya..."
    $btnFineTune.Location = New-Object System.Drawing.Point(215, 285)
    $btnFineTune.Size = New-Object System.Drawing.Size(155, 28)

    $btnSave = New-Object System.Windows.Forms.Button
    $btnSave.Text = "Save"
    $btnSave.Location = New-Object System.Drawing.Point(455, 385)
    $btnSave.Size = New-Object System.Drawing.Size(80, 28)

    $btnClose = New-Object System.Windows.Forms.Button
    $btnClose.Text = "Close"
    $btnClose.Location = New-Object System.Drawing.Point(550, 385)
    $btnClose.Size = New-Object System.Drawing.Size(85, 28)
    $btnClose.DialogResult = [System.Windows.Forms.DialogResult]::Cancel

    $btnBrowseCheckpoint.Add_Click({
            $picker = New-Object System.Windows.Forms.FolderBrowserDialog
            if ($txtCheckpoint.Text -and (Test-Path $txtCheckpoint.Text)) {
                $picker.SelectedPath = $txtCheckpoint.Text
            }
            if ($picker.ShowDialog($dlg) -eq [System.Windows.Forms.DialogResult]::OK) {
                $txtCheckpoint.Text = $picker.SelectedPath
            }
        }.GetNewClosure())

    $btnBrowseDataset.Add_Click({
            $picker = New-Object System.Windows.Forms.FolderBrowserDialog
            if ($txtDataset.Text -and (Test-Path $txtDataset.Text)) {
                $picker.SelectedPath = $txtDataset.Text
            }
            if ($picker.ShowDialog($dlg) -eq [System.Windows.Forms.DialogResult]::OK) {
                $txtDataset.Text = $picker.SelectedPath
            }
        }.GetNewClosure())

    $btnBuildAss.Add_Click({
            $basePath = $txtBase.Text.Trim('"').Trim()
            $projectFolders = Get-ProjectFolders -Base $basePath
            $assPicker = New-Object System.Windows.Forms.OpenFileDialog
            $assPicker.Title = "Choose a corrected ASS subtitle file"
            $assPicker.Filter = "ASS subtitles (*.ass)|*.ass"
            $assPicker.InitialDirectory = $projectFolders.Videos
            if ($assPicker.ShowDialog($dlg) -ne [System.Windows.Forms.DialogResult]::OK) { return }

            $assPath = $assPicker.FileName
            $assBase = [System.IO.Path]::GetFileNameWithoutExtension($assPath)
            $videoPath = $null
            foreach ($extension in $VideoExtensions) {
                $candidate = Join-Path $projectFolders.Videos ($assBase + $extension)
                if (Test-Path $candidate) {
                    $videoPath = $candidate
                    break
                }
            }
            if (-not $videoPath) {
                $videoPicker = New-Object System.Windows.Forms.OpenFileDialog
                $videoPicker.Title = "Choose the video paired with this ASS file"
                $videoPicker.Filter = "Video files (*.mp4;*.mkv;*.avi;*.mov;*.wmv;*.mpg;*.mpeg)|*.mp4;*.mkv;*.avi;*.mov;*.wmv;*.mpg;*.mpeg|All files (*.*)|*.*"
                $videoPicker.InitialDirectory = $projectFolders.Videos
                if ($videoPicker.ShowDialog($dlg) -ne [System.Windows.Forms.DialogResult]::OK) { return }
                $videoPath = $videoPicker.FileName
            }

            $trainingRoot = $txtTrainingDataDir.Text.Trim()
            if (-not $trainingRoot) { $trainingRoot = Join-Path $basePath "training_data" }
            $datasetOut = Join-Path $trainingRoot ("_dataset_from_ass_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
            if (Test-Path $datasetOut) {
                [System.Windows.Forms.MessageBox]::Show("Dataset output already exists: $datasetOut`nChoose another output location or try again.", "Surya Settings", "OK", "Warning") | Out-Null
                return
            }

            $buildScript = Join-Path $ScriptRoot "build_training_pairs_from_ass.py"
            $form.Enabled = $false
            $dlg.Enabled = $false
            try {
                $result = & $PythonExe $buildScript `
                    --videos-dir $projectFolders.Videos `
                    --crops-dir $projectFolders.Crops `
                    --output-dir $datasetOut `
                    --ass-file $assPath `
                    --video-file $videoPath 2>&1
                $exitCode = $LASTEXITCODE
                Append-Log (($result | Out-String).TrimEnd() + "`r`n")
                $metadataPath = Join-Path $datasetOut "metadata.jsonl"
                $metadataRows = if (Test-Path $metadataPath) {
                    @(Get-Content -Path $metadataPath | Where-Object { $_.Trim() }).Count
                } else { 0 }
                if ($exitCode -ne 0 -or $metadataRows -eq 0) {
                    [System.Windows.Forms.MessageBox]::Show("ASS dataset build failed or produced no usable frames (exit code $exitCode). Confirm the video has a matching crop box. See the main log for details.", "Surya Settings", "OK", "Error") | Out-Null
                }
                else {
                    $txtDataset.Text = $datasetOut
                    [System.Windows.Forms.MessageBox]::Show("ASS training dataset created:`n$datasetOut`n`nSelect this folder as the fine-tuning dataset.", "Surya Settings", "OK", "Information") | Out-Null
                }
            }
            finally {
                $dlg.Enabled = $true
                $form.Enabled = $true
                $dlg.Activate()
            }
        }.GetNewClosure())

    $btnFineTune.Add_Click({
            $datasetPath = $txtDataset.Text.Trim()
            if (-not $datasetPath -or -not (Test-Path $datasetPath)) {
                [System.Windows.Forms.MessageBox]::Show("Choose or build a training dataset folder first.", "Surya Settings", "OK", "Warning") | Out-Null
                return
            }
            $validator = & $PythonExe -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>&1
            if ($LASTEXITCODE -ne 0) {
                [System.Windows.Forms.MessageBox]::Show("Could not check the Python/PyTorch training environment:`n$($validator | Out-String)", "Surya Settings", "OK", "Error") | Out-Null
                return
            }
            $basePath = $txtBase.Text.Trim('"').Trim()
            $trainingRoot = $txtTrainingDataDir.Text.Trim()
            if (-not $trainingRoot) { $trainingRoot = Join-Path $basePath "training_data" }
            $outputPath = Get-NextVersionedFolder -ParentFolder $trainingRoot -BaseName "surya"
            $fineTuneScript = Join-Path $ScriptRoot "fine_tune_surya.py"
            $validation = & $PythonExe $fineTuneScript `
                --dataset-dir $datasetPath `
                --output-dir $outputPath `
                --max-steps 0 2>&1
            if ($LASTEXITCODE -ne 0) {
                [System.Windows.Forms.MessageBox]::Show("Training dataset validation failed:`n$($validation | Out-String)", "Surya Settings", "OK", "Error") | Out-Null
                return
            }
            Append-Log (($validation | Out-String).TrimEnd() + "`r`n")
            if (($validator | Out-String).Trim() -ne "cuda") {
                $answer = [System.Windows.Forms.MessageBox]::Show(
                    "No CUDA GPU was detected. Fine-tuning may be extremely slow or run out of memory on CPU. Continue anyway?",
                    "CPU-only fine-tuning", "YesNo", "Warning"
                )
                if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) { return }
            }

            $epochText = [string]::Format(
                [System.Globalization.CultureInfo]::InvariantCulture,
                "{0:0.0}", [double]$numEpochs.Value
            )
            $arguments = @(
                "`"$fineTuneScript`"",
                "--dataset-dir", "`"$datasetPath`"",
                "--output-dir", "`"$outputPath`"",
                "--epochs", $epochText,
                "--batch-size", [string][int]$numBatch.Value,
                "--gradient-accumulation", [string][int]$numAccumulation.Value,
                "--learning-rate", [string]::Format(
                    [System.Globalization.CultureInfo]::InvariantCulture,
                    "{0:0.######}", [double]$numLearningRate.Value
                )
            )
            try {
                Start-Process -FilePath $PythonExe -ArgumentList $arguments `
                    -WorkingDirectory $ScriptRoot | Out-Null
                [System.Windows.Forms.MessageBox]::Show("Fine-tuning started in a separate console window.`nOutput: $outputPath", "Surya Settings", "OK", "Information") | Out-Null
            }
            catch {
                [System.Windows.Forms.MessageBox]::Show("Could not start fine-tuning:`n$($_.Exception.Message)", "Surya Settings", "OK", "Error") | Out-Null
            }
        }.GetNewClosure())

    $btnSave.Add_Click({
            $global:SuryaCheckpoint = $txtCheckpoint.Text.Trim()
            $global:SuryaInteractiveReview = $chkInteractiveReview.Checked
            $global:SuryaDatasetDir = $txtDataset.Text.Trim()
            New-Item -ItemType Directory -Path $global:ConfigDir -Force | Out-Null
            @{
                OpenAiApiKey = $global:OpenAiApiKey
                OpenAiModel = $global:OpenAiModel
                SuryaCheckpoint = $global:SuryaCheckpoint
                SuryaInteractiveReview = $global:SuryaInteractiveReview
                SuryaDatasetDir = $global:SuryaDatasetDir
            } | ConvertTo-Json | Set-Content -Path $global:ConfigFile -Encoding utf8
            $dlg.Close()
        }.GetNewClosure())

    $dlg.Controls.AddRange(@(
            $chkInteractiveReview, $lblCheckpoint, $txtCheckpoint, $btnBrowseCheckpoint,
            $lblDataset, $txtDataset, $btnBrowseDataset, $lblTraining, $lblEpochs,
            $numEpochs, $lblBatch, $numBatch, $lblAccumulation, $numAccumulation,
            $lblLearningRate, $numLearningRate, $btnBuildAss, $btnFineTune,
            $btnSave, $btnClose
        ))
    $dlg.AcceptButton = $btnSave
    $dlg.CancelButton = $btnClose
    [void]$dlg.ShowDialog($form)
}

$btnBuildDataset.Add_Click({
        $base = $txtBase.Text.Trim('"').Trim()
        if (-not $base -or -not (Test-Path $base)) {
            [System.Windows.Forms.MessageBox]::Show("Please choose a valid project folder.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        $trainingDataDir = $txtTrainingDataDir.Text.Trim()
        if (-not $trainingDataDir -or -not (Test-Path $trainingDataDir)) {
            [System.Windows.Forms.MessageBox]::Show("Training-data folder not found: $trainingDataDir`n`nRun at least one video with 'Collect training data' checked first.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }

        $videoDirs = @(Get-ChildItem -Path $trainingDataDir -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path (Join-Path $_.FullName "manifest.jsonl") })
        if ($videoDirs.Count -eq 0) {
            [System.Windows.Forms.MessageBox]::Show("No per-video manifest.jsonl found under $trainingDataDir.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }

        $folders = Get-ProjectFolders -Base $base
        # Resolve each harvested video's *current* .srt path the same way
        # the main video list does, so hand-corrections made after a run
        # (wherever the output location setting put the .srt) are picked
        # up rather than the frozen manifest snapshot.
        $mapping = @{}
        foreach ($vd in $videoDirs) {
            $videoBase = $vd.Name
            $videoFile = Get-ChildItem -Path $folders.Videos -File -ErrorAction SilentlyContinue |
                Where-Object { $VideoExtensions -contains $_.Extension.ToLower() -and $_.BaseName -eq $videoBase } |
                Select-Object -First 1
            $videoDir = if ($videoFile) { $videoFile.DirectoryName } else { $folders.Videos }
            $outFolder = Get-EffectiveOutputFolder -VideoDir $videoDir -Folders $folders
            $subtitleFile = Get-LatestSubtitleFile `
                -Folder $outFolder `
                -BaseName $videoBase `
                -PreferredFormat ([string]$cmbOutputFormat.SelectedItem).ToLowerInvariant()
            $mapping[$videoBase] = if ($subtitleFile) { $subtitleFile.FullName } else { "" }
        }

        $mappingFile = Join-Path $env:TEMP ("SubsOcr_mapping_" + [guid]::NewGuid().ToString("N") + ".json")
        $mapping | ConvertTo-Json | Set-Content -Path $mappingFile -Encoding utf8
        $datasetOut = Join-Path $trainingDataDir "_dataset"

        $lblStatus.Text = "Building training dataset..."
        $form.Enabled = $false
        try {
            $buildScript = Join-Path $ScriptRoot "build_training_dataset.py"
            $result = & $PythonExe $buildScript `
                --training-data-dir $trainingDataDir `
                --mapping $mappingFile `
                --output-dir $datasetOut 2>&1
            Append-Log (($result | Out-String).TrimEnd() + "`r`n")
            [System.Windows.Forms.MessageBox]::Show("Dataset build finished. See the log for details.`n`nOutput: $datasetOut", "Subtitle OCR Extract", "OK", "Information") | Out-Null
        }
        finally {
            Remove-Item $mappingFile -Force -ErrorAction SilentlyContinue
            $form.Enabled = $true
            $lblStatus.Text = "Ready."
        }
    })

# ---------------------------------------------------------------------
# Run / tail-log / stop logic
# ---------------------------------------------------------------------

$script:proc = $null
$script:outFile = $null
$script:errFile = $null
$script:outPos = 0
$script:errPos = 0

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 250

function Append-Log {
    param([string]$Text)
    if (-not $Text) { return }
    $txtLog.AppendText($Text)
    $txtLog.SelectionStart = $txtLog.Text.Length
    $txtLog.ScrollToCaret()
}

# extract_subs.py prints two different "[n/total] ..." progress lines of
# its own while it works on a single video - a per-segment OCR line
# ("[3/225]   1.3% | elapsed ... | avg ...s/seg | ETA ... | kept N
# entries") and, during the optional LLM pass, a per-line one prefixed
# "[LLM correct n/total]". Both start with the exact same "[n/total]"
# shape Run-Batch.ps1 uses for "which video" ("[2/5] <video name>"), so
# the video-name line is picked out by filtering: its captured text never
# starts with a "n.n%" percentage, which both inner progress lines always
# do. (A lookahead on the regex itself doesn't work here - the "\s+"
# before it can backtrack to a shorter match and dodge the lookahead
# entirely, so filtering the already-captured text afterwards is more
# reliable.) The video line is tracked separately from the current
# stage/progress line so one doesn't get blown away by the other - they
# combine into one status string instead.
$script:videoLineRegex = [regex]'(?m)^\[(\d+)/(\d+)\]\s+(.+?)\s*$'
$script:ocrProgressRegex = [regex]'(?m)^\[(\d+)/(\d+)\]\s+([\d.]+%\s*\|.+?)\s*$'
$script:llmProgressRegex = [regex]'(?m)^\[LLM correct (\d+)/(\d+)\]\s+([\d.]+%\s*\|.+?)\s*$'
# Run-Batch.ps1's optional "Use GPT4o for flagged lines" pass (reocr_flagged.py)
# prints its own per-line progress as "[GPT4o reocr n/total] entry i: ...".
# The "GPT4o reocr " text right after "[" keeps this from ever matching
# videoLineRegex above (which requires a digit immediately after "[").
$script:reocrProgressRegex = [regex]'(?m)^\[GPT4o reocr (\d+)/(\d+)\]\s+(.+?)\s*$'
# Between video start and the first OCR-segment-progress line,
# extract_subs.py also prints one-off "what it's doing now" lines (frame
# extraction, segment detection, merging, kicking off the LLM pass, ...)
# with no [n/total] counter of their own. Surface the latest one of these
# too, so the stage line isn't blank during those phases.
$script:stageAnnounceRegex = [regex]'(?m)^(Extracting frames @.+|Detecting subtitle segments \.\.\.|Found \d+ candidate subtitle segments\.|Done OCR-ing all \d+ segments.*|After merging near-duplicates: .+|Running local LLM correction pass .+|LLM correction pass done\..*|Found \d+/\d+ flagged line\(s\)\..*|No .*flagged lines found.*)\s*$'

$script:currentVideoLabel = $null
$script:currentStageLabel = $null

function Update-BatchProgress {
    param([string]$Text)
    if (-not $Text) { return }

    $videoMatches = @($script:videoLineRegex.Matches($Text) | Where-Object { $_.Groups[3].Value -notmatch '^[\d.]+%' })
    if ($videoMatches.Count -gt 0) {
        $last = $videoMatches[$videoMatches.Count - 1]
        $counter = [int]$last.Groups[1].Value
        $total = [int]$last.Groups[2].Value
        $name = $last.Groups[3].Value
        $progressBatch.Maximum = [Math]::Max($total, 1)
        $progressBatch.Value = [Math]::Min([Math]::Max($counter, 0), $progressBatch.Maximum)
        $script:currentVideoLabel = "[$counter/$total] $name"
        Set-EditorVideoByName -VideoName $name
        # A new video starting means any previously-shown stage text
        # (from the prior video) is stale until a fresh one arrives.
        $script:currentStageLabel = $null
    }

    $llmMatches = $script:llmProgressRegex.Matches($Text)
    $ocrMatches = $script:ocrProgressRegex.Matches($Text)
    $reocrMatches = $script:reocrProgressRegex.Matches($Text)
    $announceMatches = $script:stageAnnounceRegex.Matches($Text)

    # Whichever of these kinds of stage-indicating line appears latest in
    # this chunk of text wins, since that's the most recent thing the
    # batch reported doing.
    $candidates = @()
    if ($llmMatches.Count -gt 0) {
        $m = $llmMatches[$llmMatches.Count - 1]
        $candidates += [pscustomobject]@{ Index = $m.Index; Text = "LLM correct $($m.Groups[1].Value)/$($m.Groups[2].Value): $($m.Groups[3].Value)" }
    }
    if ($ocrMatches.Count -gt 0) {
        $m = $ocrMatches[$ocrMatches.Count - 1]
        $candidates += [pscustomobject]@{ Index = $m.Index; Text = "OCR $($m.Groups[1].Value)/$($m.Groups[2].Value): $($m.Groups[3].Value)" }
    }
    if ($reocrMatches.Count -gt 0) {
        $m = $reocrMatches[$reocrMatches.Count - 1]
        $candidates += [pscustomobject]@{ Index = $m.Index; Text = "GPT-4o re-OCR $($m.Groups[1].Value)/$($m.Groups[2].Value): $($m.Groups[3].Value)" }
    }
    if ($announceMatches.Count -gt 0) {
        $m = $announceMatches[$announceMatches.Count - 1]
        $candidates += [pscustomobject]@{ Index = $m.Index; Text = $m.Groups[1].Value.Trim() }
    }
    if ($candidates.Count -gt 0) {
        $script:currentStageLabel = ($candidates | Sort-Object Index | Select-Object -Last 1).Text
    }

    if ($script:currentVideoLabel) { $lblStatus.Text = $script:currentVideoLabel }
    $lblStage.Text = $script:currentStageLabel
}


function Read-NewContent {
    param([string]$Path, [ref]$Position)
    if (-not (Test-Path $Path)) { return "" }
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        if ($fs.Length -le $Position.Value) { return "" }
        $fs.Seek($Position.Value, [System.IO.SeekOrigin]::Begin) | Out-Null
        $reader = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
        $text = $reader.ReadToEnd()
        $Position.Value = $fs.Position
        return $text
    }
    finally {
        $fs.Dispose()
    }
}

function Set-RunningState {
    param([bool]$Running)
    $btnRun.Enabled = -not $Running
    $btnBrowseBase.Enabled = -not $Running
    $btnRefresh.Enabled = -not $Running
    $btnSelectAll.Enabled = -not $Running
    $btnSelectNone.Enabled = -not $Running
    $btnSelectMissing.Enabled = -not $Running
    $btnPickCrop.Enabled = -not $Running
    $btnSettingsEngine.Enabled = -not $Running
    $btnSuryaSettings.Enabled = -not $Running
    $btnSettingsReocr.Enabled = -not $Running
    $listVideos.Enabled = -not $Running
    $grpOutput.Enabled = -not $Running
    $grpOptions.Enabled = -not $Running
    $grpTraining.Enabled = -not $Running
    $txtBase.Enabled = -not $Running
    $btnStop.Enabled = $Running
}

$timer.Add_Tick({
        $outText = Read-NewContent -Path $script:outFile -Position ([ref]$script:outPos)
        $errText = Read-NewContent -Path $script:errFile -Position ([ref]$script:errPos)
        if ($outText) { Append-Log $outText; Update-BatchProgress $outText }
        if ($errText) { Append-Log $errText }
        Update-SubtitleEditor

        if ($script:proc -and $script:proc.HasExited) {
            $timer.Stop()
            Start-Sleep -Milliseconds 150
            $outText = Read-NewContent -Path $script:outFile -Position ([ref]$script:outPos)
            $errText = Read-NewContent -Path $script:errFile -Position ([ref]$script:errPos)
            if ($outText) { Append-Log $outText; Update-BatchProgress $outText }
            if ($errText) { Append-Log $errText }

            $exitCode = $script:proc.ExitCode
            $lblStatus.Text = if ($exitCode -eq 0) { "Done." } else { "Finished with errors/skips (exit code $exitCode)." }
            $lblStage.Text = ""
            $progressBatch.Value = $progressBatch.Maximum
            Set-RunningState $false
            Update-VideoList

            Remove-Item $script:outFile, $script:errFile -Force -ErrorAction SilentlyContinue
            $script:proc = $null
        }
    })

$btnRun.Add_Click({
        $base = $txtBase.Text.Trim('"').Trim()
        if (-not $base -or -not (Test-Path $base)) {
            [System.Windows.Forms.MessageBox]::Show("Please choose a valid project folder.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        $checked = @($listVideos.Items | Where-Object { $_.Checked })
        if ($checked.Count -eq 0) {
            [System.Windows.Forms.MessageBox]::Show("Check at least one video to process.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        if ($radOutputCustom.Checked -and -not $txtOutputCustom.Text.Trim()) {
            [System.Windows.Forms.MessageBox]::Show("Choose a custom output folder, or pick a different output location option.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        if ($chkCollectTrainingData.Checked -and -not $txtTrainingDataDir.Text.Trim()) {
            [System.Windows.Forms.MessageBox]::Show("Choose a training-data folder, or uncheck training-data collection.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        if ((Get-SelectedEngine) -eq "surya" -and $global:SuryaCheckpoint -and -not (Test-Path $global:SuryaCheckpoint -PathType Container)) {
            [System.Windows.Forms.MessageBox]::Show("Surya checkpoint folder not found: $($global:SuryaCheckpoint)`nOpen Surya Settings and choose a valid checkpoint, or clear the setting to use the stock model.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            return
        }
        if (((Get-SelectedEngine) -eq "openai" -or $chkReocrFlagged.Checked) -and -not $global:OpenAiApiKey -and -not $env:OPENAI_API_KEY) {
            [System.Windows.Forms.MessageBox]::Show("Using GPT-4o (Engine=openai, or 'Use GPT4o for flagged lines') needs an OpenAI API key. Set one via the Settings button first.", "Subtitle OCR Extract", "OK", "Warning") | Out-Null
            Show-ApiKeySettingsDialog
            return
        }
        if ($global:OpenAiApiKey) { $env:OPENAI_API_KEY = $global:OpenAiApiKey }
        if ((Get-SelectedEngine) -eq "surya" -and $global:SuryaCheckpoint) {
            $env:SURYA_OCR_CHECKPOINT = $global:SuryaCheckpoint
        }
        elseif ((Get-SelectedEngine) -eq "surya") {
            $env:SURYA_OCR_CHECKPOINT = $null
        }
        $folders = Get-ProjectFolders -Base $base
        $videoNames = "|" + (($checked | ForEach-Object { $_.Text }) -join "|") + "|"
        $script:runOutputPaths = @{}
        $format = ([string]$cmbOutputFormat.SelectedItem).ToLowerInvariant()
        foreach ($item in $checked) {
            $videoPath = [string]$item.Tag
            $outputFolder = Get-EffectiveOutputFolder -VideoDir (Split-Path -Parent $videoPath) -Folders $folders
            $existingOutput = Get-LatestEditorOutputPath -Folder $outputFolder `
                -BaseName ([IO.Path]::GetFileNameWithoutExtension($videoPath)) -Format $format
            if ($chkOverwrite.Checked -or -not $existingOutput) {
                $script:runOutputPaths[$item.Text] = Get-NextEditorOutputPath -Folder $outputFolder `
                    -BaseName ([IO.Path]::GetFileNameWithoutExtension($videoPath)) -Format $format
            }
            else {
                $script:runOutputPaths[$item.Text] = $existingOutput
            }
        }

        $txtLog.Clear()
        $lblStatus.Text = "Running..."
        $lblStage.Text = ""
        $progressBatch.Value = 0
        $progressBatch.Maximum = [Math]::Max($checked.Count, 1)
        $script:currentVideoLabel = $null
        $script:currentStageLabel = $null
        Set-RunningState $true

        $script:outFile = Join-Path $env:TEMP ("SubsOcr_out_" + [guid]::NewGuid().ToString("N") + ".log")
        $script:errFile = Join-Path $env:TEMP ("SubsOcr_err_" + [guid]::NewGuid().ToString("N") + ".log")
        $script:outPos = 0
        $script:errPos = 0
        New-Item -Path $script:outFile -ItemType File -Force | Out-Null
        New-Item -Path $script:errFile -ItemType File -Force | Out-Null

        # Start-Process -ArgumentList does NOT auto-quote array elements
        # containing spaces, so every path-like/free-text argument below is
        # wrapped in explicit quotes to keep it as one command-line token.
        $argList = @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$BatchScript`"",
            "-VideosFolder", "`"$($folders.Videos)`"",
            "-CropsFolder", "`"$($folders.Crops)`"",
            "-LogsFolder", "`"$($folders.Logs)`"",
            "-VideoNames", "`"$videoNames`"",
            "-Engine", (Get-SelectedEngine),
            "-Language", (Get-SelectedLanguage),
            "-OutputFormat", ([string]$cmbOutputFormat.SelectedItem).ToLowerInvariant(),
            "-ConsensusFrames", [int]$numConsensus.Value,
            "-Fps", [double]$numFps.Value,
            "-PythonExe", "`"$PythonExe`""
        )
        if ($radOutputNextTo.Checked) {
            $argList += "-OutputNextToVideo"
        }
        elseif ($radOutputCustom.Checked) {
            $argList += @("-OutputFolder", "`"$($txtOutputCustom.Text.Trim())`"")
        }
        else {
            $argList += @("-OutputFolder", "`"$($folders.Subtitles)`"")
        }
        if ((Get-SelectedEngine) -eq "openai" -or $chkReocrFlagged.Checked) {
            $argList += @("-OpenAiModel", "`"$($global:OpenAiModel)`"")
        }
        if ($chkReocrFlagged.Checked) { $argList += "-ReocrFlagged" }
        if ([int]$numLimitSeg.Value -gt 0) { $argList += @("-LimitSegments", [int]$numLimitSeg.Value) }
        if ($chkKeepFrames.Checked) { $argList += "-KeepFrames" }
        if ((Get-SelectedEngine) -eq "surya" -and $global:SuryaInteractiveReview) {
            $argList += "-InteractiveReview"
        }
        if ($chkOverwrite.Checked) { $argList += "-Overwrite" }
        if ($chkLlmCorrect.Checked) {
            $argList += @(
                "-LlmCorrect",
                "-LlmModel", "`"$($txtLlmModel.Text)`"",
                "-LlmHost", "`"$($txtLlmHost.Text)`""
            )
            if ($txtGlossary.Text.Trim()) { $argList += @("-Glossary", "`"$($txtGlossary.Text.Trim())`"") }
        }
        if ($chkCollectTrainingData.Checked) {
            $argList += @("-TrainingDataDir", "`"$($txtTrainingDataDir.Text.Trim())`"")
        }

        $hostExe = (Get-Process -Id $PID).Path
        $script:proc = Start-Process -FilePath $hostExe -ArgumentList $argList `
            -NoNewWindow -PassThru `
            -RedirectStandardOutput $script:outFile `
            -RedirectStandardError $script:errFile

        $timer.Start()
    })

$btnStop.Add_Click({
        if ($script:proc -and -not $script:proc.HasExited) {
            try { $script:proc.Kill() } catch {}
            $lblStatus.Text = "Stopped."
            $lblStage.Text = ""
        }
    })

$btnClearLog.Add_Click({ $txtLog.Clear() })

$form.Add_FormClosing({
        if ($script:proc -and -not $script:proc.HasExited) {
            try { $script:proc.Kill() } catch {}
        }
        Remove-Item $script:outFile, $script:errFile -Force -ErrorAction SilentlyContinue
    })

$form.Add_Shown({
        $availableWidth = $splitMain.ClientSize.Width
        $preferredDistance = [Math]::Max(800, [Math]::Min(900, $availableWidth - 480 - $splitMain.SplitterWidth))
        $splitMain.SplitterDistance = $preferredDistance
        $splitMain.Panel1MinSize = 800
        $splitMain.Panel2MinSize = 480
        Update-VideoList
    })
$form.Add_Activated({
        Check-ExternalFixedChange
    })

[System.Windows.Forms.Application]::EnableVisualStyles()
[void]$form.ShowDialog()
