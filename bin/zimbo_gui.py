#!/usr/bin/env python3
"""PySide6 desktop interface for Zimbo's subtitle OCR workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QFile,
    QItemSelection,
    QItemSelectionModel,
    QProcess,
    QProcessEnvironment,
    QSize,
    QUrl,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QCloseEvent, QFontDatabase, QIcon, QPainter, QPalette, QPen, QPixmap, QTextCursor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenuBar,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabBar,
    QToolButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from caption_metadata import (
    load_caption_crop,
    load_deleted_cues,
    load_my_subtitle_format,
    save_deleted_cues,
    save_my_subtitle_format,
    write_caption_crop_mapping,
)
from secure_key import load_openai_key, save_openai_key
from subtitle_editor_io import (
    OCR_REVIEW_MARKER,
    align_fixed_entries,
    fix_rtl_unicode_controls,
    read_ass_style,
    read_document,
    srt_to_ass_document,
    strip_rtl_unicode_controls,
    timestamp_to_ass,
    timestamp_to_seconds,
    update_ass_style,
    validate_document,
    write_staged_document,
)
from zimbo_version import __commit__, __commit_date__, __github_url__, __version__


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".mpg", ".mpeg"}
VIDEO_LINE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+?)\s*$")
OCR_LINE = re.compile(r"^\[(\d+)/(\d+)\]\s+([\d.]+%\s*\|.+?)\s*$")
LLM_LINE = re.compile(r"^\[LLM correct (\d+)/(\d+)\]\s+([\d.]+%\s*\|.+?)\s*$")
REOCR_LINE = re.compile(r"^\[GPT4o reocr (\d+)/(\d+)\]\s+(.+?)\s*$")
PROJECT_FILE_SUFFIX = "_zimboproject.json"
PROJECT_SETTING_KEYS = (
    "ProjectFolder",
    "ProjectName",
    "VideosFolder",
    "SubtitlesFolder",
    "CropsFolder",
    "LogsFolder",
    "TrainingDataDir",
    "SubtitleOutputMode",
    "OutputFormat",
    "Engine",
    "Language",
    "ConsensusFrames",
    "Fps",
    "LimitSegments",
    "NewVersion",
    "ResumeExisting",
    "LlmCorrect",
    "LlmModel",
    "LlmHost",
    "Glossary",
    "ReocrFlagged",
    "SuryaCheckpoint",
    "SuryaInteractiveReview",
    "SuryaDatasetDir",
    "TrainingEpochs",
    "TrainingBatchSize",
    "TrainingGradientAccumulation",
    "TrainingLearningRate",
    "OpenAiModel",
    "CollectTrainingData",
)
APP_SETTING_KEYS = ("OpenAiApiKey", "DarkMode", "ProjectFile")
PROJECT_FOLDER_KEYS = {
    "VideosFolder": "videos",
    "SubtitlesFolder": "subtitles",
    "CropsFolder": "crops",
    "LogsFolder": "logs",
    "TrainingDataDir": "training_data",
}
PROJECT_DATA_PATH_SETTING_KEYS = frozenset(
    (*PROJECT_FOLDER_KEYS.keys(), "SuryaDatasetDir")
)


def apply_application_palette(dark_mode: bool) -> None:
    app = QApplication.instance()
    if app is None:
        return
    palette = app.style().standardPalette()
    if dark_mode:
        palette.setColor(QPalette.ColorRole.Window, QColor("#202124"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#d7dbe0"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#202328"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#292d33"))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#343a42"))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#d7dbe0"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#d7dbe0"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#363b43"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#d7dbe0"))
        palette.setColor(QPalette.ColorRole.BrightText, QColor("#f2f4f7"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#496b8c"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#f2f4f7"))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#939ba5"))
    app.setPalette(palette)


def resource_path(name: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / name


def load_icon(name: str) -> QIcon:
    path = resource_path(name)
    icon = QIcon(str(path))
    if icon.isNull():
        raise OSError(f"Could not load application icon: {path}")
    return icon


def application_root() -> Path:
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        if executable_dir.parent.name.casefold() in {"build", "dist"}:
            return executable_dir.parent.parent
        return executable_dir
    return Path(__file__).resolve().parent


def application_data_root() -> Path:
    root = application_root()
    if getattr(sys, "frozen", False) and (root / "bin").is_dir():
        return root / "bin"
    return root


def config_path() -> Path:
    return application_data_root() / ".user-data" / "config.json"


def migrate_settings_folder(path: Path) -> None:
    data_root = path.parent
    if path.name != "config.json" or data_root.name != ".user-data":
        return
    if not data_root.is_dir():
        return
    candidates = [
        folder / "config.json" for folder in
        (data_root / "Zimbo", data_root / "SubsOCRExtract_Batch")
        if (folder / "config.json").is_file()
    ]
    if not candidates:
        return
    if path.exists():
        if path.is_file() and all(candidate.read_bytes() == path.read_bytes() for candidate in candidates):
            return
        raise ValueError("Cannot migrate application settings automatically; multiple settings folders exist.")
    if len(candidates) != 1:
        raise ValueError("Cannot migrate application settings automatically; multiple settings folders exist.")
    candidates[0].rename(path)
    if not any(candidates[0].parent.iterdir()):
        candidates[0].parent.rmdir()


def remove_legacy_api_key(path: Path) -> None:
    if not path.is_file():
        return
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict):
        raise ValueError("Saved settings must contain a JSON object.")
    if "OpenAiApiKey" not in values:
        return
    del values["OpenAiApiKey"]
    fd, temp_path = tempfile.mkstemp(prefix=".zimbo-settings-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(values, stream, indent=2)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def welcome_dark_mode() -> bool:
    path = config_path()
    try:
        migrate_settings_folder(path)
        if not path.is_file():
            return False
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("Saved settings must contain a JSON object.")
        return bool(values.get("DarkMode", False))
    except (OSError, ValueError) as exc:
        QMessageBox.warning(None, "Settings", f"Could not load theme preference:\n{exc}")
        return False


def save_welcome_dark_mode(enabled: bool) -> None:
    path = config_path()
    migrate_settings_folder(path)
    values = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    if not isinstance(values, dict):
        raise ValueError("Saved settings must contain a JSON object.")
    legacy = values.get("OpenAiApiKey")
    if legacy is not None and not isinstance(legacy, str):
        raise ValueError("The old OpenAI key has an invalid format.")
    if legacy:
        stored = load_openai_key()
        if stored is not None and stored != legacy:
            raise ValueError("The registry key differs from the old settings key.")
        if stored is None:
            save_openai_key(legacy)
    values.pop("OpenAiApiKey", None)
    values["DarkMode"] = enabled
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".zimbo-settings-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(values, stream, indent=2)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def last_project_file_from_settings() -> Path | None:
    settings_path = config_path()
    try:
        migrate_settings_folder(settings_path)
        if not settings_path.is_file():
            return None
        settings = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        QMessageBox.warning(
            None,
            "Settings",
            f"Could not read the last-project setting from:\n{settings_path}\n\n{exc}",
        )
        return None
    if not isinstance(settings, dict):
        QMessageBox.warning(
            None, "Settings", f"Saved settings must contain a JSON object:\n{settings_path}"
        )
        return None
    value = settings.get("ProjectFile")
    if not isinstance(value, str) or not value.strip():
        return None
    project_file = Path(value).expanduser()
    if not project_file.is_absolute():
        project_file = application_root() / project_file
    project_file = project_file.resolve()
    return project_file if project_file.is_file() else None


def model_cache_path() -> Path:
    root = application_data_root() / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def python_executable() -> str | None:
    configured = os.environ.get("ZIMBO_PYTHON")
    if configured and Path(configured).is_file():
        return configured
    return shutil.which("python") or shutil.which("python3")


def python_runtime_error(executable: str | None) -> str | None:
    if not executable:
        return "Python 3.11 was not found. Install it or set ZIMBO_PYTHON to its executable."
    try:
        result = subprocess.run(
            [
                executable,
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Could not check the Python runtime:\n{exc}"
    if result.returncode != 0:
        return f"Could not check the Python runtime:\n{result.stderr.strip()}"
    version = result.stdout.strip()
    if version != "3.11":
        return f"Python 3.11 is required; found Python {version or 'unknown'}."
    return None


def project_folders(base: Path) -> dict[str, Path]:
    return {
        "videos": base / "videos",
        "crops": base / "crops",
        "subtitles": base / "subtitles",
        "training_data": base / "training_data",
        "logs": base / "logs",
    }


def move_project_root_videos(root: Path, videos: Path) -> list[tuple[str, str]]:
    if root.resolve() == videos.resolve():
        return []
    moved = []
    for source in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
        if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        number = 0
        while True:
            name = source.name if number == 0 else f"{source.stem} ({number}){source.suffix}"
            destination = videos / name
            if destination.exists():
                number += 1
                continue
            file = QFile(str(source))
            if file.rename(str(destination)):
                moved.append((source.name, name))
                break
            if destination.exists():
                number += 1
                continue
            raise OSError(f"Could not move {source.name}: {file.errorString()}")
    return moved


def project_json_filename(project_name: str) -> str:
    name = project_name.strip()
    invalid_characters = r'[<>:"/\\|?*\x00-\x1f]'
    reserved_names = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{number}" for number in range(1, 10)),
        *(f"LPT{number}" for number in range(1, 10)),
    }
    if (
        not name
        or name in {".", ".."}
        or name.endswith((".", " "))
        or re.search(invalid_characters, name)
        or name.split(".", 1)[0].upper() in reserved_names
    ):
        raise ValueError("Project Name must be a valid Windows file name.")
    return f"{name}{PROJECT_FILE_SUFFIX}"


def project_settings_path(base: Path, project_name: str | None = None) -> Path:
    return base / project_json_filename(project_name or base.name or "Project")


def default_project_settings(base: Path) -> dict:
    folders = project_folders(base)
    return {
        "ProjectFolder": str(base),
        "ProjectName": base.name or "Project",
        "VideosFolder": str(folders["videos"]),
        "SubtitlesFolder": str(folders["subtitles"]),
        "CropsFolder": str(folders["crops"]),
        "LogsFolder": str(folders["logs"]),
        "TrainingDataDir": str(folders["training_data"]),
        "SubtitleOutputMode": "project",
        "OutputFormat": "SRT",
        "Engine": "surya",
        "Language": "he",
        "ConsensusFrames": 3,
        "Fps": 5.0,
        "LimitSegments": 0,
        "NewVersion": False,
        "ResumeExisting": False,
        "LlmCorrect": True,
        "LlmModel": "aya-expanse:8b",
        "LlmHost": "http://localhost:11434",
        "Glossary": "",
        "ReocrFlagged": False,
        "SuryaCheckpoint": "",
        "SuryaInteractiveReview": False,
        "SuryaDatasetDir": "",
        "TrainingEpochs": 3.0,
        "TrainingBatchSize": 1,
        "TrainingGradientAccumulation": 4,
        "TrainingLearningRate": 0.00001,
        "OpenAiModel": "gpt-4o",
        "CollectTrainingData": False,
    }


def load_project_settings(path: Path) -> dict:
    path = path.expanduser()
    if not path.exists():
        return default_project_settings(path.parent)
    if not path.is_file():
        raise ValueError(f"Project file path is not a file: {path}")
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict):
        raise ValueError(f"Project file must contain a JSON object: {path}")
    root_value = values.get("ProjectFolder", ".")
    if not isinstance(root_value, str):
        raise ValueError(f"ProjectFolder must be a string: {path}")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()
    settings = default_project_settings(root)
    for key in PROJECT_SETTING_KEYS:
        if key in values:
            settings[key] = values[key]
    settings["ProjectFolder"] = str(root)
    if not isinstance(settings["ProjectName"], str):
        raise ValueError(f"Project setting ProjectName must be a string: {path}")
    if not settings["ProjectName"].strip():
        settings["ProjectName"] = root.name or "Project"
    settings["ProjectName"] = settings["ProjectName"].strip()
    project_json_filename(settings["ProjectName"])
    for key in PROJECT_FOLDER_KEYS:
        value = settings[key]
        if not isinstance(value, str):
            raise ValueError(f"Project setting {key} must be a string: {path}")
        folder = Path(value).expanduser()
        if not folder.is_absolute():
            folder = root / folder
        folder = folder.resolve()
        if not is_within_project(folder, root):
            raise ValueError(f"Project setting {key} must stay inside {root}")
        settings[key] = str(folder)
    for key in ("SuryaCheckpoint", "SuryaDatasetDir"):
        value = settings[key]
        if not isinstance(value, str):
            raise ValueError(f"Project setting {key} must be a string: {path}")
        if value:
            setting_path = Path(value).expanduser()
            if not setting_path.is_absolute():
                setting_path = root / setting_path
            setting_path = setting_path.resolve()
            if key in PROJECT_DATA_PATH_SETTING_KEYS and not is_within_project(
                setting_path, root
            ):
                raise ValueError(f"Project setting {key} must stay inside {root}")
            settings[key] = str(setting_path)
    if settings["SubtitleOutputMode"] not in {"project", "next_to_video"}:
        raise ValueError(f"Invalid SubtitleOutputMode in project file: {path}")
    if settings["OutputFormat"] not in {"SRT", "ASS"}:
        raise ValueError(f"Invalid OutputFormat in project file: {path}")
    return settings


def save_project_settings(path: Path, settings: dict) -> Path:
    path = path.expanduser().resolve()
    root = Path(settings.get("ProjectFolder") or path.parent).expanduser().resolve()
    complete_settings = default_project_settings(root)
    complete_settings.update(settings)
    settings = complete_settings
    if not isinstance(settings["ProjectName"], str):
        raise ValueError("Project setting ProjectName must be a string.")
    settings["ProjectName"] = settings["ProjectName"].strip()
    project_json_filename(settings["ProjectName"])
    root.mkdir(parents=True, exist_ok=True)
    values: dict[str, object] = {"project_format_version": 1}
    for key in PROJECT_SETTING_KEYS:
        value = settings[key]
        if key == "ProjectFolder":
            try:
                value = os.path.relpath(root, path.parent)
            except ValueError:
                value = str(root)
        elif key in PROJECT_FOLDER_KEYS:
            folder = Path(value).expanduser()
            if not folder.is_absolute():
                folder = root / folder
            folder = folder.resolve()
            if not is_within_project(folder, root):
                raise ValueError(f"Project setting {key} must stay inside {root}")
            folder.mkdir(parents=True, exist_ok=True)
            value = str(folder.relative_to(root))
        elif key in {"SuryaCheckpoint", "SuryaDatasetDir"} and value:
            setting_path = Path(value).expanduser()
            if not setting_path.is_absolute():
                setting_path = root / setting_path
            setting_path = setting_path.resolve()
            if key in PROJECT_DATA_PATH_SETTING_KEYS and not is_within_project(
                setting_path, root
            ):
                raise ValueError(f"Project setting {key} must stay inside {root}")
            try:
                value = str(setting_path.relative_to(root))
            except ValueError:
                value = str(setting_path)
        values[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")
    return path


def is_within_project(path: Path, project_root: Path) -> bool:
    project_root = project_root.expanduser().resolve()
    path = path.expanduser()
    if not path.is_absolute():
        path = project_root / path
    try:
        path.resolve().relative_to(project_root)
    except ValueError:
        return False
    return True


def latest_versioned_file(folder: Path, basename: str, suffix: str) -> Path | None:
    if not folder.is_dir():
        return None
    escaped = re.escape(basename)
    pattern = re.compile(rf"^{escaped}_v(\d+)\.{re.escape(suffix)}$", re.IGNORECASE)
    matches = []
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if path.is_file() and match:
            matches.append((int(match.group(1)), path))
    if matches:
        return max(matches, key=lambda item: item[0])[1]
    legacy = folder / f"{basename}.{suffix}"
    return legacy if legacy.is_file() else None


def latest_subtitle(folder: Path, basename: str, preferred_format: str) -> Path | None:
    for suffix in (preferred_format, "ass" if preferred_format == "srt" else "srt"):
        candidate = latest_versioned_file(folder, basename, suffix)
        if candidate:
            return candidate
    return None


def next_versioned_output(folder: Path, basename: str, suffix: str) -> Path:
    latest = latest_versioned_file(folder, basename, suffix)
    version = 1
    if latest:
        match = re.search(r"_v(\d+)$", latest.stem, re.IGNORECASE)
        if match:
            version = int(match.group(1)) + 1
    return folder / f"{basename}_v{version:03d}.{suffix}"


def output_path_for_run(
    folder: Path,
    basename: str,
    suffix: str,
    *,
    resume: bool = False,
    new_version: bool = False,
) -> Path:
    if resume and new_version:
        raise ValueError("Continue existing subtitle and Create a new version cannot both be selected.")
    existing = latest_versioned_file(folder, basename, suffix)
    if resume and existing is not None:
        return existing
    if new_version or existing is None:
        return next_versioned_output(folder, basename, suffix)
    return existing


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SettingsDialog(QDialog):
    def __init__(self, parent: QWidget, settings: dict):
        super().__init__(parent)
        self.settings = dict(settings)
        self.pending_ass_dataset = None
        self.pending_fine_tune = None
        self.setWindowTitle("OCR settings")
        self.resize(540, 430)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.checkpoint_edit = QLineEdit(settings.get("SuryaCheckpoint", ""))
        checkpoint_row, checkpoint_button = self._path_row(self.checkpoint_edit)
        form.addRow("Surya checkpoint:", checkpoint_row)

        self.interactive_review = QCheckBox("Review uncertain frames interactively")
        self.interactive_review.setChecked(bool(settings.get("SuryaInteractiveReview")))
        form.addRow("", self.interactive_review)

        self.dataset_edit = QLineEdit(settings.get("SuryaDatasetDir", ""))
        dataset_row, dataset_button = self._path_row(self.dataset_edit)
        form.addRow("Training dataset:", dataset_row)

        self.api_key = QLineEdit(settings.get("OpenAiApiKey", ""))
        self.api_key.setEchoMode(QLineEdit.Password)
        form.addRow("OpenAI API key:", self.api_key)
        self.openai_model = QLineEdit(settings.get("OpenAiModel", "gpt-4o"))
        form.addRow("OpenAI model:", self.openai_model)

        self.epochs = QDoubleSpinBox()
        self.epochs.setRange(0.5, 100)
        self.epochs.setSingleStep(0.5)
        self.epochs.setValue(float(settings.get("TrainingEpochs", 3)))
        form.addRow("Fine-tune epochs:", self.epochs)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 64)
        self.batch_size.setValue(int(settings.get("TrainingBatchSize", 1)))
        form.addRow("Batch size:", self.batch_size)
        self.gradient_accumulation = QSpinBox()
        self.gradient_accumulation.setRange(1, 128)
        self.gradient_accumulation.setValue(
            int(settings.get("TrainingGradientAccumulation", 4))
        )
        form.addRow("Gradient accumulation:", self.gradient_accumulation)
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(6)
        self.learning_rate.setRange(0.000001, 0.01)
        self.learning_rate.setSingleStep(0.000001)
        self.learning_rate.setValue(float(settings.get("TrainingLearningRate", 0.00001)))
        form.addRow("Learning rate:", self.learning_rate)
        layout.addLayout(form)

        actions = QHBoxLayout()
        self.test_key_button = QPushButton("Test API key")
        self.test_key_button.clicked.connect(self.test_api_key)
        actions.addWidget(self.test_key_button)
        self.build_ass_button = QPushButton("Build dataset from ASS…")
        self.build_ass_button.clicked.connect(self.build_ass_dataset)
        actions.addWidget(self.build_ass_button)
        self.fine_tune_button = QPushButton("Fine-tune Surya…")
        self.fine_tune_button.clicked.connect(self.fine_tune)
        actions.addWidget(self.fine_tune_button)
        layout.addLayout(actions)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        checkpoint_button.clicked.connect(
            lambda: self._browse_directory(self.checkpoint_edit)
        )
        dataset_button.clicked.connect(
            lambda: self._browse_directory(
                self.dataset_edit,
                str(parent._project_folders()["training_data"]),
            )
        )

    @staticmethod
    def _path_row(edit: QLineEdit):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        button = QPushButton("Browse…")
        layout.addWidget(button)
        return row, button

    def _browse_directory(self, edit: QLineEdit, initial_directory: str = "") -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Choose folder", edit.text() or initial_directory
        )
        if path:
            edit.setText(str(Path(path).expanduser().resolve()))

    def test_api_key(self) -> None:
        key = self.api_key.text().strip()
        if not key:
            self.status.setText("Enter an API key first.")
            return
        self.test_key_button.setEnabled(False)
        self.status.setText("Testing key…")
        QApplication.processEvents()
        request = urllib.request.Request(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                self.status.setText(f"Key works (HTTP {response.status}).")
        except Exception as exc:
            self.status.setText(f"Key test failed: {exc}")
        finally:
            self.test_key_button.setEnabled(True)

    def build_ass_dataset(self) -> None:
        ass_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose corrected ASS subtitle",
            str(self.parent()._project_folders()["subtitles"]),
            "ASS (*.ass)",
        )
        if not ass_path:
            return
        project_root = Path(self.parent().project_edit.text()).expanduser()
        if not is_within_project(Path(ass_path), project_root):
            QMessageBox.warning(
                self, "Build dataset from ASS",
                "Choose a subtitle inside the selected project folder.",
            )
            return
        base = Path(ass_path).stem
        video_root = self.parent()._project_folders()["videos"]
        video_path = next(
            (video_root / f"{base}{ext}" for ext in VIDEO_EXTENSIONS if (video_root / f"{base}{ext}").is_file()),
            None,
        )
        if video_path is None:
            selected, _ = QFileDialog.getOpenFileName(
                self, "Choose paired video", str(video_root), "Video files (*.mp4 *.mkv *.avi *.mov *.wmv *.mpg *.mpeg)"
            )
            if not selected:
                return
            video_path = Path(selected)
        if not is_within_project(video_path, project_root):
            QMessageBox.warning(
                self, "Build dataset from ASS",
                "Choose a video inside the selected project folder.",
            )
            return
        self.pending_ass_dataset = {
            "ass": ass_path,
            "video": str(video_path),
        }
        self.status.setText("ASS/video pair selected. Click Save to start building the dataset.")

    def fine_tune(self) -> None:
        dataset = self.dataset_edit.text().strip()
        if not dataset or not (Path(dataset) / "metadata.jsonl").is_file():
            QMessageBox.warning(self, "Fine-tune Surya", "Choose a dataset containing metadata.jsonl first.")
            return
        self.pending_fine_tune = {
            "dataset": dataset,
            "epochs": self.epochs.value(),
            "batch_size": self.batch_size.value(),
            "gradient_accumulation": self.gradient_accumulation.value(),
            "learning_rate": self.learning_rate.value(),
        }
        self.status.setText("Fine-tune settings ready. Click Save to start training.")

    def values(self) -> dict:
        values = {
            "SuryaCheckpoint": self.checkpoint_edit.text().strip(),
            "SuryaInteractiveReview": self.interactive_review.isChecked(),
            "SuryaDatasetDir": self.dataset_edit.text().strip(),
            "OpenAiApiKey": self.api_key.text().strip(),
            "OpenAiModel": self.openai_model.text().strip() or "gpt-4o",
            "TrainingEpochs": self.epochs.value(),
            "TrainingBatchSize": self.batch_size.value(),
            "TrainingGradientAccumulation": self.gradient_accumulation.value(),
            "TrainingLearningRate": self.learning_rate.value(),
        }
        if self.pending_ass_dataset:
            values["_PendingAssDataset"] = self.pending_ass_dataset
        if self.pending_fine_tune:
            values["_PendingFineTune"] = self.pending_fine_tune
        return values


class TitleBar(QWidget):
    def __init__(self, window: QMainWindow):
        super().__init__(window)
        self.window = window
        self._drag_offset = None
        self.setObjectName("titleBar")
        self.setFixedHeight(40)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 0, 0)
        layout.setSpacing(8)
        self.icon_label = QLabel(self)
        self.icon_label.setPixmap(window.windowIcon().pixmap(24, 24))
        layout.addWidget(self.icon_label)
        self.title = QLabel(window.windowTitle())
        self.title.setObjectName("windowTitleLabel")
        layout.addWidget(self.title)
        layout.addStretch(1)
        self.dark_toggle = QToolButton(self)
        self.dark_toggle.setObjectName("darkModeToggle")
        self.dark_toggle.setText("\u2600")
        self.dark_toggle.setCheckable(True)
        self.dark_toggle.setToolTip("Toggle dark mode")
        self.dark_toggle.setAccessibleName("Toggle dark mode")
        layout.addWidget(self.dark_toggle)
        self.minimize_button = QToolButton(self)
        self.minimize_button.setObjectName("titleBarButton")
        self.minimize_button.setText("\ue921")
        self.minimize_button.setToolTip("Minimize")
        self.minimize_button.setAccessibleName("Minimize")
        self.minimize_button.setFixedSize(46, 40)
        self.minimize_button.clicked.connect(window.showMinimized)
        layout.addWidget(self.minimize_button)
        self.maximize_button = QToolButton(self)
        self.maximize_button.setObjectName("titleBarButton")
        self.maximize_button.setFixedSize(46, 40)
        self.maximize_button.clicked.connect(self.toggle_maximized)
        self.sync_window_state()
        layout.addWidget(self.maximize_button)
        self.close_button = QToolButton(self)
        self.close_button.setObjectName("titleBarCloseButton")
        self.close_button.setText("\ue8bb")
        self.close_button.setToolTip("Close")
        self.close_button.setAccessibleName("Close")
        self.close_button.setFixedSize(46, 40)
        self.close_button.clicked.connect(window.close)
        layout.addWidget(self.close_button)
        self.project_title = QLabel(self)
        self.project_title.setObjectName("windowTitleLabel")
        self.project_title.setAlignment(Qt.AlignCenter)
        self.project_title.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.set_dark_mode(False)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "project_title"):
            inset = max(self.title.geometry().right() + 12, self.width() - self.dark_toggle.x() + 8)
            self.project_title.setGeometry(inset, 0, max(0, self.width() - 2 * inset), self.height())

    def set_project_name(self, name: str) -> None:
        self.project_title.setText(name)
        self.project_title.setToolTip(name)
        self.window.setWindowTitle(
            f"Zimbo {__version__} | Inteligent Subtitle Workstation — {name}"
        )

    def toggle_maximized(self) -> None:
        if self.window.isMaximized():
            self.window.showNormal()
        else:
            self.window.showMaximized()
        self.sync_window_state()

    def sync_window_state(self) -> None:
        maximized = self.window.isMaximized()
        self.maximize_button.setText("\ue923" if maximized else "\ue922")
        label = "Restore Down" if maximized else "Maximize"
        self.maximize_button.setToolTip(label)
        self.maximize_button.setAccessibleName(label)

    def set_dark_mode(self, enabled: bool) -> None:
        self.dark_toggle.setText("\u263e" if enabled else "\u2600")
        if enabled:
            title_bg = "#202124"
            title_text = "#e1e4e8"
            hover_bg = "#383b40"
            pressed_bg = "#45494f"
            toggle_hover = "#34383e"
            toggle_checked = "#273b4d"
            toggle_checked_text = "#c5e0f7"
            border = "#34373c"
        else:
            title_bg = "#f3f3f3"
            title_text = "#1c1c1c"
            hover_bg = "#e5e5e5"
            pressed_bg = "#d6d6d6"
            toggle_hover = "#e8e8e8"
            toggle_checked = "#dcecff"
            toggle_checked_text = "#004e8a"
            border = "#e5e5e5"
        self.setStyleSheet(
            f"""
            QWidget#titleBar {{
                background-color: {title_bg};
                border-bottom: 1px solid {border};
            }}
            QLabel#windowTitleLabel {{
                background: transparent;
                color: {title_text};
                font-family: "Segoe UI";
                font-size: 12px;
                font-weight: 400;
            }}
            QToolButton#darkModeToggle {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 14px;
                color: {title_text};
                font-family: "Segoe UI";
                font-size: 20px;
                padding: 2px 12px;
            }}
            QToolButton#darkModeToggle:hover {{
                background-color: {toggle_hover};
            }}
            QToolButton#darkModeToggle:checked {{
                background-color: {toggle_checked};
                color: {toggle_checked_text};
            }}
            QToolButton#titleBarButton, QToolButton#titleBarCloseButton {{
                background: transparent;
                border: 0;
                border-radius: 0;
                color: {title_text};
                font-family: "Segoe MDL2 Assets";
                font-size: 10px;
                padding: 0;
            }}
            QToolButton#titleBarButton:hover {{
                background-color: {hover_bg};
            }}
            QToolButton#titleBarButton:pressed {{
                background-color: {pressed_bg};
            }}
            QToolButton#titleBarCloseButton:hover {{
                background-color: #c42b1c;
                color: #ffffff;
            }}
            QToolButton#titleBarCloseButton:pressed {{
                background-color: #a52114;
                color: #ffffff;
            }}
            """
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.window.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton and not self.window.isMaximized():
            self.window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.toggle_maximized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class ActionProgressBar(QProgressBar):
    def __init__(self):
        self._action = ""
        super().__init__()

    def set_action(self, action: str) -> None:
        self._action = action
        self.setToolTip(action)
        self.update()

    def text(self) -> str:
        return self._action


class WorkspaceDock(QDockWidget):
    def __init__(self, title: str, widget: QWidget, parent: QMainWindow):
        super().__init__(title, parent)
        self.setObjectName("workspace" + re.sub(r"\W+", "", title))
        self.setWidget(widget)
        title_bar = QWidget(self)
        layout = QHBoxLayout(title_bar)
        layout.setContentsMargins(8, 1, 2, 1)
        layout.setSpacing(2)
        label = QLabel(title, title_bar)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(label, 1)
        self.pin_button = QToolButton(title_bar)
        self.pin_button.clicked.connect(lambda: self.setFloating(not self.isFloating()))
        layout.addWidget(self.pin_button)
        self.close_button = QToolButton(title_bar)
        self.close_button.setText("\u00d7")
        self.close_button.setToolTip(f"Hide {title}")
        self.close_button.setAccessibleName(f"Hide {title}")
        self.close_button.clicked.connect(self.close)
        layout.addWidget(self.close_button)
        for button in (self.pin_button, self.close_button):
            button.setFixedSize(22, 22)
            button.setStyleSheet("padding: 0px;")
        self.setTitleBarWidget(title_bar)
        self.topLevelChanged.connect(self._update_pin_button)
        self._update_pin_button(False)

    def _update_pin_button(self, floating: bool) -> None:
        image = QPixmap(20, 20)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.WindowText), 1.6))
        if floating:
            painter.drawLine(7, 4, 13, 4)
            painter.drawLine(8, 4, 8, 10)
            painter.drawLine(12, 4, 12, 10)
            painter.drawLine(6, 11, 14, 11)
            painter.drawLine(10, 11, 10, 17)
        else:
            painter.drawRect(4, 7, 9, 9)
            painter.drawLine(7, 4, 16, 4)
            painter.drawLine(16, 4, 16, 13)
            painter.drawLine(13, 13, 16, 13)
        painter.end()
        self.pin_button.setIcon(QIcon(image))
        self.pin_button.setIconSize(QSize(16, 16))
        self.pin_button.setToolTip("Pin into workspace" if floating else "Detach panel")
        self.pin_button.setAccessibleName(self.pin_button.toolTip())

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "pin_button"):
            self._update_pin_button(self.isFloating())


class SubtitleStyleDialog(QDialog):
    def __init__(self, style: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("My Subtitle Style")
        self.colors = {key: style[key] for key in ("primarycolour", "outlinecolour")}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.font_name = QComboBox()
        self.font_name.setEditable(True)
        self.font_name.addItems(QFontDatabase.families())
        self.font_name.setCurrentText(style["fontname"])
        form.addRow("Font", self.font_name)
        self.font_size = QDoubleSpinBox()
        self.font_size.setRange(1, 1000)
        self.font_size.setDecimals(2)
        self.font_size.setValue(style["fontsize"])
        form.addRow("Font size", self.font_size)
        self.bold = QCheckBox("Bold")
        self.bold.setChecked(style["bold"])
        self.italic = QCheckBox("Italic")
        self.italic.setChecked(style["italic"])
        emphasis = QHBoxLayout()
        emphasis.addWidget(self.bold)
        emphasis.addWidget(self.italic)
        form.addRow("Font style", emphasis)
        self.color_buttons = {}
        for key, label in (("primarycolour", "Text color"), ("outlinecolour", "Outline color")):
            button = QPushButton()
            button.clicked.connect(lambda _checked=False, color_key=key: self._choose_color(color_key))
            self.color_buttons[key] = button
            self._update_color_button(key)
            form.addRow(label, button)
        self.alignment = QComboBox()
        for value, name in enumerate(
            ("Bottom left", "Bottom center", "Bottom right", "Middle left", "Middle center",
             "Middle right", "Top left", "Top center", "Top right"), start=1,
        ):
            self.alignment.addItem(name, value)
        self.alignment.setCurrentIndex(style["alignment"] - 1)
        form.addRow("Position", self.alignment)
        self.margins = {}
        for key, label in (("marginl", "Left margin"), ("marginr", "Right margin"), ("marginv", "Vertical margin")):
            margin = QSpinBox()
            margin.setRange(0, 9999)
            margin.setValue(style[key])
            self.margins[key] = margin
            form.addRow(label, margin)
        layout.addLayout(form)
        note = QLabel("Applies to all ASS styles. Inline formatting may override these settings. "
                      "Changes are staged until Save.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_color_button(self, key: str) -> None:
        color = QColor(self.colors[key])
        text = "#000000" if color.lightness() > 127 else "#ffffff"
        self.color_buttons[key].setText(color.name().upper())
        self.color_buttons[key].setStyleSheet(f"background-color: {color.name()}; color: {text};")

    def _choose_color(self, key: str) -> None:
        color = QColorDialog.getColor(QColor(self.colors[key]), self, "Choose subtitle color")
        if color.isValid():
            self.colors[key] = color.name().upper()
            self._update_color_button(key)

    def style_values(self) -> dict:
        return {
            "fontname": self.font_name.currentText(),
            "fontsize": self.font_size.value(),
            "bold": self.bold.isChecked(),
            "italic": self.italic.isChecked(),
            "alignment": self.alignment.currentData(),
            **self.colors,
            **{key: control.value() for key, control in self.margins.items()},
        }


class ClickableVideoWidget(QWidget):
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.video_sink = QVideoSink(self)
        self.video_sink.videoFrameChanged.connect(self._set_video_frame)
        self._frame = QVideoFrame()
        self.subtitle = ""
        self.subtitle_style = None
        self.script_resolution = (384, 288)

    def _set_video_frame(self, frame: QVideoFrame) -> None:
        self._frame = frame
        self.update()

    def set_subtitle(self, text: str) -> None:
        if self.subtitle != text:
            self.subtitle = text
            self.update()

    def set_subtitle_style(self, style: dict | None, resolution: tuple[int, int] = (384, 288)) -> None:
        self.subtitle_style = style
        self.script_resolution = resolution
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111111"))
        if self._frame.isValid():
            options = QVideoFrame.PaintOptions()
            options.paintFlags = QVideoFrame.PaintOptions.PaintFlag.DontDrawSubtitles
            self._frame.paint(painter, self.rect(), options)
        if self.subtitle:
            font = painter.font()
            style = self.subtitle_style
            if style:
                scale_x = self.width() / self.script_resolution[0]
                scale_y = self.height() / self.script_resolution[1]
                font.setFamily(style["fontname"])
                font.setPixelSize(max(1, round(style["fontsize"] * scale_y)))
                font.setBold(style["bold"])
                font.setItalic(style["italic"])
                alignment = style["alignment"] - 1
                horizontal = (Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignHCenter, Qt.AlignmentFlag.AlignRight)
                vertical = (Qt.AlignmentFlag.AlignBottom, Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignTop)
                flags = horizontal[alignment % 3] | vertical[alignment // 3] | Qt.TextFlag.TextWordWrap
                rect = self.rect().adjusted(
                    round(style["marginl"] * scale_x), round(style["marginv"] * scale_y),
                    -round(style["marginr"] * scale_x), -round(style["marginv"] * scale_y),
                )
            else:
                font.setPixelSize(18)
                font.setBold(True)
                flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom | Qt.TextFlag.TextWordWrap
                rect = self.rect().adjusted(18, 0, -18, -14)
            painter.setFont(font)
            painter.setPen(QColor(style["outlinecolour"] if style else "#000000"))
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                painter.drawText(rect.translated(dx, dy), flags, self.subtitle)
            painter.setPen(QColor(style["primarycolour"] if style else "#ffffff"))
            painter.drawText(rect, flags, self.subtitle)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class WelcomeTitleBar(QWidget):
    def __init__(self, dialog: QDialog):
        super().__init__(dialog)
        self.dialog = dialog
        self._drag_offset = None
        self.setObjectName("welcomeTitleBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(46)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 6, 0)
        layout.setSpacing(10)
        icon = QLabel(self)
        icon.setPixmap(dialog.windowIcon().pixmap(27, 27))
        layout.addWidget(icon)
        title = QLabel("Welcome to Zimbo", self)
        title.setObjectName("welcomeTitleText")
        layout.addWidget(title)
        layout.addStretch()
        self.dark_toggle = QToolButton(self)
        self.dark_toggle.setObjectName("welcomeDarkToggle")
        self.dark_toggle.setCheckable(True)
        self.dark_toggle.setToolTip("Toggle dark mode")
        self.dark_toggle.setAccessibleName("Toggle dark mode")
        layout.addWidget(self.dark_toggle)
        close = QToolButton(self)
        close.setObjectName("welcomeClose")
        close.setText("\u00d7")
        close.setAccessibleName("Close")
        close.setToolTip("Close")
        close.setFixedSize(40, 40)
        close.clicked.connect(dialog.reject)
        layout.addWidget(close)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.dialog.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.dialog.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class WelcomeDialog(QDialog):
    def __init__(self, last_project_file: Path | None = None, dark_mode: bool = False):
        super().__init__()
        self.setWindowTitle("Welcome to Zimbo")
        self.setWindowIcon(load_icon("Zimbo_NoText.ico"))
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setObjectName("welcomeDialog")
        self.setMinimumWidth(780)
        self.choice: str | None = None
        self.project_file: Path | None = None
        self.last_project_file = (
            last_project_file.expanduser().resolve()
            if last_project_file is not None
            else None
        )

        self._light_stylesheet = """
            QDialog#welcomeDialog { background: #f3f3f3; border: 1px solid #0067d9; }
            QWidget#welcomeTitleBar { background: #006bdc; }
            QWidget#welcomeContent { background: #f3f3f3; }
            QLabel#welcomeTitleText { color: white; font: 20px "Segoe UI"; background: transparent; }
            QToolButton#welcomeClose { color: white; background: transparent; border: 0; font-size: 28px; }
            QToolButton#welcomeClose:hover { background: #c42b1c; }
            QToolButton#welcomeDarkToggle { color: white; background: #3088e4; border: 0; border-radius: 14px; font-size: 20px; padding: 2px 12px; }
            QLabel#welcomeWordmark { color: #110b1b; font: bold 48px "Segoe UI"; background: transparent; }
            QLabel#welcomeHeading { color: #110b1b; font: bold 28px "Segoe UI"; background: transparent; }
            QLabel#welcomeDescription { color: #282632; font: 16px "Segoe UI"; background: transparent; }
            QFrame#welcomeDivider { color: #b7b7b7; }
            QFrame#welcomeUnderline { background: #ffc400; border-radius: 3px; }
            QPushButton#welcomeAction, QPushButton#welcomeLast, QPushButton#welcomeCancel {
                color: #111111; background: #e7e7e7; border: 1px solid #9d9d9d;
                border-radius: 6px; font: 16px "Segoe UI"; padding: 10px 18px;
            }
            QPushButton#welcomeAction:hover, QPushButton#welcomeLast:hover,
            QPushButton#welcomeCancel:hover { background: #d7eaff; border-color: #006bdc; }
            QPushButton#welcomeAction:default, QPushButton#welcomeAction:focus {
                border: 2px solid #006bdc; background: #d7eaff;
            }
            QPushButton#welcomeLast:disabled { color: #7a7a7a; background: #ededed; border-color: #c9c9c9; }
        """
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.title_bar = WelcomeTitleBar(self)
        layout.addWidget(self.title_bar)

        content = QWidget(self)
        content.setObjectName("welcomeContent")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(34, 26, 34, 22)
        content_layout.setSpacing(18)
        intro = QHBoxLayout()
        intro.setSpacing(20)
        logo = QLabel(content)
        logo.setPixmap(load_icon("Zimbo_Transparent.ico").pixmap(112, 112))
        intro.addWidget(logo)
        wordmark_layout = QVBoxLayout()
        wordmark_layout.setSpacing(0)
        wordmark = QLabel("Zimbo", content)
        wordmark.setObjectName("welcomeWordmark")
        wordmark_layout.addWidget(wordmark)
        underline = QFrame(content)
        underline.setObjectName("welcomeUnderline")
        underline.setFixedHeight(6)
        wordmark_layout.addWidget(underline)
        intro.addLayout(wordmark_layout)
        divider = QFrame(content)
        divider.setObjectName("welcomeDivider")
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setFixedHeight(86)
        intro.addWidget(divider)
        greeting = QVBoxLayout()
        greeting.setSpacing(6)
        title = QLabel("Welcome to Zimbo", content)
        title.setObjectName("welcomeHeading")
        greeting.addWidget(title)
        description = QLabel("Choose where to load or create a subtitle project.", content)
        description.setObjectName("welcomeDescription")
        description.setWordWrap(True)
        greeting.addWidget(description)
        intro.addLayout(greeting, 1)
        content_layout.addLayout(intro)

        self.open_last_project_button = QPushButton("Open Last Project")
        self.open_last_project_button.setObjectName("welcomeLast")
        self.open_last_project_button.setEnabled(
            self.last_project_file is not None and self.last_project_file.is_file()
        )
        if self.last_project_file is not None:
            self.open_last_project_button.setToolTip(str(self.last_project_file))
        actions = QHBoxLayout()
        actions.setSpacing(12)
        self.new_project_button = QPushButton("Create New Project")
        self.open_project_button = QPushButton("Open Existing Project…")
        for button in (self.new_project_button, self.open_project_button):
            button.setObjectName("welcomeAction")
            button.setMinimumHeight(56)
            button.setIconSize(QSize(26, 26))
        self.new_project_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon))
        self.open_project_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        actions.addWidget(self.new_project_button, 1)
        actions.addWidget(self.open_project_button, 1)
        content_layout.addLayout(actions)
        bottom = QHBoxLayout()
        bottom.addWidget(self.open_last_project_button)
        bottom.addStretch()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("welcomeCancel")
        bottom.addWidget(self.cancel_button)
        content_layout.addLayout(bottom)
        layout.addWidget(content)

        # Clear Qt's implicit default while retaining Enter activation for a focused button.
        self.new_project_button.setDefault(True)
        self.new_project_button.setDefault(False)
        self.new_project_button.clicked.connect(self.choose_new_project)
        self.open_project_button.clicked.connect(self.choose_existing_project)
        self.open_last_project_button.clicked.connect(self.choose_last_project)
        self.cancel_button.clicked.connect(self.reject)
        self.title_bar.dark_toggle.setChecked(dark_mode)
        self._apply_dark_mode(dark_mode)
        self.title_bar.dark_toggle.toggled.connect(self.set_dark_mode)

    def _apply_dark_mode(self, enabled: bool) -> None:
        apply_application_palette(enabled)
        self.title_bar.dark_toggle.setText("\u263e" if enabled else "\u2600")
        if enabled:
            self.setStyleSheet(self._light_stylesheet + """
                QDialog#welcomeDialog, QWidget#welcomeContent { background: #242629; color: #e1e4e8; }
                QWidget#welcomeTitleBar { background: #202124; }
                QLabel#welcomeWordmark, QLabel#welcomeHeading, QLabel#welcomeDescription { color: #e1e4e8; }
                QPushButton#welcomeAction, QPushButton#welcomeLast, QPushButton#welcomeCancel {
                    color: #e1e4e8; background: #363a40; border-color: #646a73;
                }
                QPushButton#welcomeAction:default, QPushButton#welcomeAction:focus {
                    background: #363a40;
                }
                QPushButton#welcomeAction:hover, QPushButton#welcomeLast:hover, QPushButton#welcomeCancel:hover {
                    background: #46505c;
                }
                QPushButton#welcomeLast:disabled { color: #858b92; background: #303236; }
                QToolButton#welcomeDarkToggle { color: #ffffff; background: #34383e; border: 0; border-radius: 14px; font-size: 20px; padding: 2px 12px; }
            """)
        else:
            self.setStyleSheet(self._light_stylesheet)

    def set_dark_mode(self, enabled: bool) -> None:
        try:
            save_welcome_dark_mode(enabled)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Settings", f"Could not save theme preference:\n{exc}")
            self.title_bar.dark_toggle.blockSignals(True)
            self.title_bar.dark_toggle.setChecked(not enabled)
            self.title_bar.dark_toggle.blockSignals(False)
            return
        self._apply_dark_mode(enabled)

    def choose_new_project(self) -> None:
        self.choice = "new"
        self.accept()

    def choose_existing_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Zimbo project",
            str(application_root()),
            "Zimbo project (*_zimboproject.json);;JSON files (*.json)",
        )
        if path:
            self.project_file = Path(path).expanduser().resolve()
            self.choice = "open"
            self.accept()

    def choose_last_project(self) -> None:
        if self.last_project_file is None:
            return
        if not self.last_project_file.is_file():
            self.open_last_project_button.setEnabled(False)
            QMessageBox.warning(
                self,
                "Open Last Project",
                f"The last project file no longer exists:\n{self.last_project_file}",
            )
            return
        self.project_file = self.last_project_file
        self.choice = "open"
        self.accept()


class CropPreview(QLabel):
    def __init__(self):
        super().__init__()
        self._source_pixmap = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(220, 130)
        self.setMaximumHeight(190)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.set_placeholder("Select a generated caption to view its OCR crop.")

    def set_placeholder(self, text: str) -> None:
        self._source_pixmap = QPixmap()
        self.setPixmap(QPixmap())
        self.setText(text)

    def set_image(self, path: Path) -> bool:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            return False
        self._source_pixmap = pixmap
        self.setText("")
        self._update_pixmap()
        return True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self._source_pixmap.isNull() or self.contentsRect().isEmpty():
            return
        self.setPixmap(
            self._source_pixmap.scaled(
                self.contentsRect().size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class CaptionTextEdit(QPlainTextEdit):
    editingFinished = Signal()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.editingFinished.emit()


class CaptionDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index) -> None:
        if OCR_REVIEW_MARKER in str(index.data() or ""):
            option = QStyleOptionViewItem(option)
            option.palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#df5353"))
        super().paint(painter, option, index)


class MainWindow(QMainWindow):
    def __init__(
        self,
        project_override: Path | None = None,
        startup_project_file: Path | None = None,
        start_new_project: bool = False,
    ):
        super().__init__()
        self.setWindowTitle(f"Zimbo {__version__} | Inteligent Subtitle Workstation")
        self.setWindowIcon(load_icon("Zimbo_NoText.ico"))
        self.resize(1600, 960)
        self.setMinimumSize(1024, 640)
        self._secret_storage_error = False
        self.application_settings = (
            {} if project_override is not None else self._load_settings()
        )
        self.project_override = project_override
        self._startup_project_pending = (
            start_new_project or startup_project_file is not None
        )
        if project_override is not None:
            initial_root = Path(project_override).expanduser().resolve()
        elif start_new_project:
            initial_root = application_root()
        elif startup_project_file is not None:
            initial_root = Path(startup_project_file).expanduser().resolve().parent
        else:
            initial_root = Path(
                self.application_settings.get("ProjectFolder") or application_root()
            ).expanduser().resolve()
        self._legacy_project_settings = {
            key: self.application_settings[key]
            for key in PROJECT_SETTING_KEYS
            if key in self.application_settings
        }
        self.settings = default_project_settings(initial_root)
        self.settings.update(self._legacy_project_settings)
        self.settings["ProjectFolder"] = str(initial_root)
        self.settings["ProjectFile"] = str(
            project_settings_path(initial_root)
            if project_override is not None or start_new_project
            else (
                Path(startup_project_file).expanduser().resolve()
                if startup_project_file is not None
                else self.application_settings.get(
                    "ProjectFile", project_settings_path(initial_root)
                )
            )
        )
        for key in APP_SETTING_KEYS:
            if (
                key == "ProjectFile"
                and (
                    project_override is not None
                    or startup_project_file is not None
                    or start_new_project
                )
            ):
                continue
            if key in self.application_settings:
                self.settings[key] = self.application_settings[key]
        self.python = python_executable()
        self.run_output_paths: dict[str, Path] = {}
        self.current_player_video: Path | None = None
        self.current_generated: Path | None = None
        self.current_fixed: Path | None = None
        self.saved_fixed_path: Path | None = None
        self.deleted_cues: dict[int, dict] = {}
        self.fixed_document: dict | None = None
        self.fixed_dirty = False
        self.fixed_playback_entries: list[tuple[float, float, str, int]] = []
        self.pending_playback_seek: int | None = None
        self.crop_process: QProcess | None = None
        self.crop_request: dict | None = None
        self.generated_fingerprint: tuple[int, int] | None = None
        self.last_fixed_hash: str | None = None
        self.external_hash: str | None = None
        self.prompted_external_hash: str | None = None
        self.fixed_external_conflict = False
        self.editor_loaded = False
        self.updating_grids = False
        self.batch_process: QProcess | None = None
        self.aux_process: QProcess | None = None
        self._ollama_network = QNetworkAccessManager(self)
        self._ollama_run: tuple[str, str] | None = None
        self._ollama_marker_dir: tempfile.TemporaryDirectory | None = None
        self._ollama_reply: QNetworkReply | None = None
        self._close_after_model_unload = False
        self.temp_mapping: Path | None = None
        self.crop_queue: list[Path] = []
        self.current_video_label = ""
        self.current_stage_label = ""
        self.failed_batch_videos: list[str] = []
        self.follow_batch_video = True
        self._selecting_batch_video = False
        self._progress_output = {False: "", True: ""}
        self._active_project: Path | None = None
        self._project_settings_load_failed = False
        self._build_ui()
        if start_new_project:
            self._apply_project_settings(
                default_project_settings(initial_root),
                project_settings_path(initial_root),
            )
        elif startup_project_file is not None:
            if not Path(startup_project_file).expanduser().is_file():
                self._project_settings_load_failed = True
                QMessageBox.critical(
                    self,
                    "Open Project",
                    f"Project file not found:\n{startup_project_file}",
                )
            else:
                self._load_project_settings()
                if not self._project_settings_load_failed:
                    self._startup_project_pending = False
                    if self.project_override is None:
                        self._save_settings()
        else:
            self._load_project_settings(allow_legacy=self.project_override is None)
        self._connect_ui()
        self._apply_engine_state()
        self._apply_dark_mode(bool(self.settings.get("DarkMode", False)))
        self.refresh_videos()
        self.editor_timer = QTimer(self)
        self.editor_timer.setInterval(500)
        self.editor_timer.timeout.connect(self.update_editor)
        self.editor_timer.start()

    def _load_settings(self) -> dict:
        path = config_path()
        value = {}
        try:
            migrate_settings_folder(path)
        except (OSError, ValueError) as exc:
            self._secret_storage_error = True
            QMessageBox.warning(
                self, "Settings", f"Could not migrate application settings:\n{exc}"
            )
            return {}
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(value, dict):
                    raise ValueError("Saved settings must contain a JSON object.")
            except (OSError, ValueError) as exc:
                self._secret_storage_error = True
                QMessageBox.warning(
                    self, "Settings", f"Could not load saved settings from:\n{path}\n\n{exc}"
                )
                return {}
        try:
            stored = load_openai_key()
            legacy = value.get("OpenAiApiKey")
            if legacy is not None and not isinstance(legacy, str):
                raise ValueError("The old OpenAI key has an invalid format.")
            if legacy:
                if stored is None:
                    save_openai_key(legacy)
                    stored = legacy
                elif stored != legacy:
                    raise ValueError(
                        "The registry key differs from the old settings key. "
                        "Choose the key to keep in OpenAI settings."
                    )
            remove_legacy_api_key(path)
            value.pop("OpenAiApiKey", None)
            if stored is not None:
                value["OpenAiApiKey"] = stored
        except (OSError, ValueError) as exc:
            self._secret_storage_error = True
            QMessageBox.warning(
                self, "OpenAI key storage",
                "Could not securely load or migrate the OpenAI key. "
                "Any old key remains in the settings file until this is resolved.\n\n"
                f"{exc}",
            )
        return value

    def _save_settings(self) -> bool:
        path = config_path()
        if self._secret_storage_error:
            QMessageBox.critical(
                self, "OpenAI key storage",
                "Settings were not saved because secure key storage needs attention. "
                "Open OpenAI settings and save the desired key again.",
            )
            return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            values = {
                key: self.settings[key]
                for key in APP_SETTING_KEYS
                if key in self.settings and key != "OpenAiApiKey"
            }
            values["ProjectFile"] = str(self._project_file())
            path.write_text(json.dumps(values, indent=2), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(
                self, "Settings", f"Could not save settings to:\n{path}\n\n{exc}"
            )
            return False
        self.settings["ProjectFile"] = str(self._project_file())
        return True

    def _load_project_settings(self, allow_legacy: bool = False) -> None:
        path = self._project_file()
        self._project_settings_load_failed = False
        try:
            if allow_legacy and not path.exists():
                project_values = default_project_settings(self._base())
                project_values.update(self._legacy_project_settings)
                project_values["ProjectFolder"] = str(self._base())
            else:
                project_values = load_project_settings(path)
            self._apply_project_settings(project_values, path)
        except (OSError, ValueError) as exc:
            self._project_settings_load_failed = True
            QMessageBox.warning(
                self, "Project settings", f"Could not load project file:\n{path}\n\n{exc}"
            )

    def _save_project_settings(self, project_file: Path | None = None) -> bool:
        if self._project_settings_load_failed:
            QMessageBox.critical(
                self, "Project settings",
                "The current project file could not be loaded and was not overwritten.",
            )
            return False
        source_path = (project_file or self._project_file()).resolve()
        try:
            values = self._collect_project_settings()
            target_path = source_path.with_name(
                project_json_filename(values["ProjectName"])
            )
            if source_path != target_path and target_path.exists():
                raise FileExistsError(
                    f"A project file already exists at the name-derived path:\n{target_path}"
                )
            saved_path = save_project_settings(target_path, values)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(
                self,
                "Project settings",
                f"Could not save project file from:\n{source_path}\n\n{exc}",
            )
            return False
        self.project_file_edit.setText(str(saved_path))
        values["ProjectFile"] = str(saved_path)
        self.settings.update(values)
        self.settings["ProjectFile"] = str(saved_path)
        self.title_bar.set_project_name(values["ProjectName"])
        self._active_project = saved_path
        if source_path != saved_path and source_path.is_file():
            try:
                source_path.unlink()
            except OSError as exc:
                QMessageBox.warning(
                    self,
                    "Project file renamed",
                    f"The project was saved as:\n{saved_path}\n\n"
                    f"The previous JSON file could not be removed:\n{source_path}\n\n{exc}",
                )
        if source_path != saved_path and self.project_override is None:
            self._save_settings()
        return True

    def _build_ui(self) -> None:
        self.setWindowFlag(Qt.FramelessWindowHint, True)
        main_root = QWidget(self)
        main_layout = QVBoxLayout(main_root)
        main_layout.setContentsMargins(1, 1, 1, 1)
        main_layout.setSpacing(0)
        self.title_bar = TitleBar(self)
        main_layout.addWidget(self.title_bar)
        menu_row = QWidget(main_root)
        menu_layout = QGridLayout(menu_row)
        menu_layout.setContentsMargins(0, 0, 0, 0)
        menu_layout.setSpacing(0)
        menu_layout.setColumnStretch(0, 1)
        menu_layout.setColumnStretch(2, 1)
        self.main_menubar = QMenuBar(menu_row)
        self.main_menubar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        file_menu = self.main_menubar.addMenu("File")
        self.import_subtitle_action = file_menu.addAction("Import My Subtitle…")
        self.export_subtitle_action = file_menu.addAction("Export My Subtitle…")
        project_menu = self.main_menubar.addMenu("Project")
        self.new_project_action = project_menu.addAction("New Project")
        self.open_project_action = project_menu.addAction("Open Project…")
        project_menu.addSeparator()
        self.project_settings_action = project_menu.addAction("Project Settings…")
        options_menu = self.main_menubar.addMenu("Options")
        self.ocr_options_action = options_menu.addAction("OCR Options…")
        self.training_options_action = options_menu.addAction("Training…")
        self.main_menubar.addMenu("View")
        self.window_menu = self.main_menubar.addMenu("Window")
        help_menu = self.main_menubar.addMenu("Help")
        self.about_action = help_menu.addAction("About Zimbo")
        self.layout_tabs = QTabBar(menu_row)
        for name in ("Edit", "OCR", "Transcribe", "Translate"):
            self.layout_tabs.addTab(name)
        self.layout_tabs.setCurrentIndex(1)
        menu_layout.addWidget(self.main_menubar, 0, 0)
        menu_layout.addWidget(self.layout_tabs, 0, 1)
        main_layout.addWidget(menu_row)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(340)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)

        self.project_edit = QLineEdit(str(self.settings["ProjectFolder"]))
        self.project_browse = QPushButton("Browse…")
        project_row = QWidget()
        project_row_layout = QHBoxLayout(project_row)
        project_row_layout.setContentsMargins(0, 0, 0, 0)
        project_row_layout.addWidget(self.project_edit, 1)
        project_row_layout.addWidget(self.project_browse)

        self.project_name_edit = QLineEdit(str(self.settings["ProjectName"]))
        self.project_file_edit = QLineEdit(str(self.settings.get("ProjectFile", "")))
        self.project_file_browse = QPushButton("Browse…")
        project_file_row = QWidget()
        project_file_layout = QHBoxLayout(project_file_row)
        project_file_layout.setContentsMargins(0, 0, 0, 0)
        project_file_layout.addWidget(self.project_file_edit, 1)
        project_file_layout.addWidget(self.project_file_browse)

        self.folder_edits: dict[str, QLineEdit] = {}
        self.folder_browse_buttons: dict[str, QPushButton] = {}
        project_box = QGroupBox("Project folders")
        project_form = QFormLayout(project_box)
        project_form.addRow("Project folder:", project_row)
        project_form.addRow("Project name:", self.project_name_edit)
        project_form.addRow("Project file:", project_file_row)
        for key, label in (
            ("VideosFolder", "Videos:"),
            ("SubtitlesFolder", "Subtitles:"),
            ("CropsFolder", "Crops:"),
            ("TrainingDataDir", "Training data:"),
            ("LogsFolder", "Logs:"),
        ):
            edit = QLineEdit(str(self.settings.get(key, "")))
            browse = QPushButton("Browse…")
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(edit, 1)
            row_layout.addWidget(browse)
            self.folder_edits[key] = edit
            self.folder_browse_buttons[key] = browse
            project_form.addRow(label, row)
        self.project_dialog = QDialog(self)
        self.project_dialog.setWindowTitle("Project Settings")
        self.project_dialog.resize(760, 520)
        project_dialog_layout = QVBoxLayout(self.project_dialog)
        project_dialog_layout.addWidget(project_box)
        self.project_dialog_buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        self.project_dialog_buttons.accepted.connect(self.accept_project_settings)
        self.project_dialog_buttons.rejected.connect(self.project_dialog.reject)

        self.refresh_button = QPushButton("Refresh")
        project_summary = QWidget()
        project_summary_layout = QHBoxLayout(project_summary)
        project_summary_layout.setContentsMargins(0, 0, 0, 0)
        self.project_label = QLabel("")
        self.project_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        project_summary_layout.addWidget(self.project_label, 1)
        project_summary_layout.addWidget(self.refresh_button)
        left_layout.addWidget(project_summary)

        self.video_table = QTableWidget(0, 4)
        self.video_table.setHorizontalHeaderLabels(["Video", "Crop", "Subtitle", "Log"])
        self.video_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.video_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.video_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.video_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.video_table.verticalHeader().setVisible(False)
        self.video_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((300, 70, 90, 70)):
            self.video_table.setColumnWidth(column, width)
        self.video_table.setMinimumHeight(190)

        video_actions = QHBoxLayout()
        self.select_all_button = QPushButton("Select all")
        self.select_none_button = QPushButton("Select none")
        self.select_missing_button = QPushButton("Select missing")
        self.crop_button = QPushButton("Pick crop for checked")
        for button in (self.select_all_button, self.select_none_button, self.select_missing_button, self.crop_button):
            video_actions.addWidget(button)
        video_content = QWidget()
        video_content_layout = QVBoxLayout(video_content)
        video_content_layout.setContentsMargins(0, 0, 0, 0)
        video_content_layout.addWidget(self.video_table)
        video_content_layout.addLayout(video_actions)
        self.video_toggle = QToolButton()
        self.video_toggle.setText("Videos (check the ones to process)")
        self.video_toggle.setCheckable(True)
        self.video_toggle.setChecked(True)
        self.video_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.video_toggle.setArrowType(Qt.DownArrow)
        self.video_toggle.toggled.connect(
            lambda visible: (
                video_content.setVisible(visible),
                self.video_toggle.setArrowType(Qt.DownArrow if visible else Qt.RightArrow),
            )
        )
        left_layout.addWidget(self.video_toggle)
        left_layout.addWidget(video_content)

        output_box = QGroupBox("Subtitle output location")
        output_layout = QGridLayout(output_box)
        self.output_project = QRadioButton("Project subtitles folder")
        self.output_next_to = QRadioButton("Next to each video")
        self.output_project.setChecked(
            self.settings.get("SubtitleOutputMode", "project") == "project"
        )
        self.output_next_to.setChecked(
            self.settings.get("SubtitleOutputMode") == "next_to_video"
        )
        self.output_format = QComboBox()
        self.output_format.addItems(["SRT", "ASS"])
        self.output_format.setCurrentText(self.settings.get("OutputFormat", "SRT"))
        output_layout.addWidget(self.output_project, 0, 0)
        output_layout.addWidget(self.output_next_to, 0, 1)
        output_layout.addWidget(QLabel("Subtitle format:"), 1, 0)
        output_layout.addWidget(self.output_format, 1, 1)
        project_dialog_layout.addWidget(output_box)
        project_dialog_layout.addWidget(self.project_dialog_buttons)

        options_box = QGroupBox("OCR options")
        options = QGridLayout(options_box)
        self.engine = QComboBox()
        self.engine.addItem("Surya", "surya")
        self.engine.addItem("OpenAI", "openai")
        self.engine.addItem("Tesseract", "tesseract")
        self.engine.setCurrentIndex(
            max(0, self.engine.findData(self.settings.get("Engine", "surya")))
        )
        self.engine_settings_button = QPushButton("OpenAI settings")
        self.surya_settings_button = QPushButton("Surya settings")
        self.language = QComboBox()
        self.language.addItem("Hebrew", "he")
        self.language.addItem("English", "en")
        self.language.setCurrentIndex(
            max(0, self.language.findData(self.settings.get("Language", "he")))
        )
        self.consensus = QSpinBox()
        self.consensus.setRange(1, 20)
        self.consensus.setValue(int(self.settings.get("ConsensusFrames", 3)))
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.1, 60)
        self.fps.setDecimals(1)
        self.fps.setValue(float(self.settings.get("Fps", 5)))
        self.limit_segments = QSpinBox()
        self.limit_segments.setRange(0, 100000)
        self.limit_segments.setValue(int(self.settings.get("LimitSegments", 0)))
        self.new_version = QCheckBox("Create a new version")
        self.new_version.setChecked(bool(self.settings.get("NewVersion", False)))
        self.resume_existing = QCheckBox(
            "Automatically resume processing from last timing if a subtitle file exists"
        )
        self.resume_existing.setChecked(
            bool(self.settings.get("ResumeExisting", False))
        )
        self.resume_existing.setToolTip(
            "Resume the latest subtitle in the selected output format, or create one "
            "if none exists. Segment limits are ignored when resuming."
        )
        self.llm_correct = QCheckBox("Fix subtitle text with local LLM (Ollama)")
        self.llm_correct.setChecked(bool(self.settings.get("LlmCorrect", True)))
        self.llm_model = QLineEdit(self.settings.get("LlmModel", "aya-expanse:8b"))
        self.llm_host = QLineEdit(self.settings.get("LlmHost", "http://localhost:11434"))
        self.glossary = QLineEdit(self.settings.get("Glossary", ""))
        self.glossary_browse = QPushButton("Browse…")
        self.glossary_clear = QPushButton("Clear")
        self.reocr_flagged = QCheckBox("Use GPT-4o for flagged lines")
        self.reocr_flagged.setChecked(bool(self.settings.get("ReocrFlagged", False)))
        self.reocr_settings_button = QPushButton("OpenAI settings")
        self.training_collect = QCheckBox("Collect training data during this run")
        self.training_collect.setChecked(
            bool(self.settings.get("CollectTrainingData", False))
        )
        self.training_dir = QLineEdit(str(self.settings.get("TrainingDataDir", "")))
        self.training_browse = QPushButton("Browse…")
        self.build_dataset_button = QPushButton("Build dataset")
        self.learn_button = QPushButton("Learn from corrected subtitles…")

        options.addWidget(QLabel("Engine:"), 0, 0)
        options.addWidget(self.engine, 0, 1)
        options.addWidget(self.engine_settings_button, 0, 2)
        options.addWidget(self.surya_settings_button, 0, 3)
        options.addWidget(QLabel("Language:"), 1, 0)
        options.addWidget(self.language, 1, 1)
        options.addWidget(QLabel("Consensus frames:"), 1, 2)
        options.addWidget(self.consensus, 1, 3)
        options.addWidget(QLabel("Sample FPS:"), 2, 0)
        options.addWidget(self.fps, 2, 1)
        options.addWidget(QLabel("Limit segments (0 = all):"), 2, 2)
        options.addWidget(self.limit_segments, 2, 3)
        options.addWidget(self.new_version, 3, 0, 1, 2)
        options.addWidget(self.resume_existing, 3, 2, 1, 2)
        options.addWidget(self.llm_correct, 4, 0, 1, 4)
        options.addWidget(QLabel("Ollama model:"), 5, 0)
        options.addWidget(self.llm_model, 5, 1)
        options.addWidget(QLabel("Host:"), 5, 2)
        options.addWidget(self.llm_host, 5, 3)
        options.addWidget(QLabel("Glossary:"), 6, 0)
        options.addWidget(self.glossary, 6, 1, 1, 2)
        options.addWidget(self.glossary_browse, 6, 3)
        options.addWidget(self.glossary_clear, 7, 3)
        options.addWidget(self.reocr_flagged, 7, 0, 1, 2)
        options.addWidget(self.reocr_settings_button, 7, 2)
        self.ocr_dialog = QDialog(self)
        self.ocr_dialog.setWindowTitle("OCR Options")
        ocr_dialog_layout = QVBoxLayout(self.ocr_dialog)
        ocr_dialog_layout.addWidget(options_box)
        self.ocr_dialog_buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        self.ocr_dialog_buttons.accepted.connect(self.accept_ocr_options)
        self.ocr_dialog_buttons.rejected.connect(self.ocr_dialog.reject)
        ocr_dialog_layout.addWidget(self.ocr_dialog_buttons)

        training_box = QGroupBox("Surya training data (optional)")
        training = QGridLayout(training_box)
        training.addWidget(self.training_collect, 0, 0, 1, 3)
        training.addWidget(QLabel("Folder:"), 1, 0)
        training.addWidget(self.training_dir, 1, 1)
        training.addWidget(self.training_browse, 1, 2)
        training.addWidget(self.build_dataset_button, 2, 1)
        training.addWidget(self.learn_button, 2, 2)
        self.training_dialog = QDialog(self)
        self.training_dialog.setWindowTitle("Training")
        training_dialog_layout = QVBoxLayout(self.training_dialog)
        training_dialog_layout.addWidget(training_box)
        self.training_advanced_button = QPushButton("Training model settings…")
        training_dialog_layout.addWidget(self.training_advanced_button)
        self.training_dialog_buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        self.training_dialog_buttons.accepted.connect(self.accept_training_options)
        self.training_dialog_buttons.rejected.connect(self.training_dialog.reject)
        training_dialog_layout.addWidget(self.training_dialog_buttons)

        run_row = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_from_position_button = QPushButton("Run from current position")
        self.run_from_position_button.setToolTip(
            "Reprocess from the playhead and save completed captions as processing advances."
        )
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.log_button = QPushButton("Log")
        run_row.addWidget(self.run_button)
        run_row.addWidget(self.run_from_position_button)
        run_row.addWidget(self.stop_button)
        run_row.addWidget(self.log_button)
        self.ocr_status_label = QLabel("OCR idle")
        self.ocr_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        run_row.addWidget(self.ocr_status_label, 1)
        run_row.addStretch(1)
        left_layout.addLayout(run_row)
        self.processing_crop_preview = CropPreview()
        self.processing_crop_preview.setMaximumHeight(90)
        self.processing_crop_preview.setMinimumHeight(70)
        self.processing_crop_preview.set_placeholder("OCR crop preview")
        left_layout.addWidget(self.processing_crop_preview)
        self.progress = ActionProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.set_action("Ready.")
        self.progress.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.progress)
        left_layout.addStretch(1)

        log_pane = QWidget()
        log_layout = QVBoxLayout(log_pane)
        log_layout.setContentsMargins(4, 4, 4, 4)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(140)
        log_layout.addWidget(self.log)
        self.clear_log_button = QPushButton("Clear log")
        log_layout.addWidget(self.clear_log_button, 0, Qt.AlignRight)
        left_scroll.setWidget(left)

        self.generated_grid, self.generated_path_label = self._make_editor_pane(
            "Generated subtitle — read-only", editable=False
        )
        self.fixed_grid, self.fixed_path_label = self._make_editor_pane(
            "My Subtitle", editable=True
        )
        fixed_pane = QWidget()
        fixed_layout = QVBoxLayout(fixed_pane)
        fixed_layout.setContentsMargins(4, 4, 4, 4)
        self.fixed_path_label = QLabel("Select a video to view My Subtitle.")
        self.fixed_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.fixed_path_label.setWordWrap(True)
        self.fixed_path_label.setFixedHeight(38)
        fixed_layout.addWidget(self.fixed_path_label)
        edit_buttons = QHBoxLayout()
        self.save_fixed_button = QPushButton("Save")
        self.reload_fixed_button = QPushButton("Reload")
        self.style_fixed_button = QPushButton("Style")
        self.style_fixed_button.setEnabled(False)
        self.style_fixed_button.setToolTip("Change the style of an ASS subtitle.")
        self.delete_fixed_button = QPushButton("Toggle selected")
        self.delete_fixed_button.setEnabled(False)
        self.delete_fixed_button.setToolTip(
            "Include or exclude the selected cues when saving _my."
        )
        edit_buttons.addWidget(self.save_fixed_button)
        edit_buttons.addWidget(self.reload_fixed_button)
        edit_buttons.addWidget(self.style_fixed_button)
        edit_buttons.addWidget(self.delete_fixed_button)
        self.rtl_button = QPushButton("RTL")
        self.rtl_button.setToolTip("Fix RTL using Unicode controls in the selected captions.")
        self.rtl_button.setEnabled(False)
        edit_buttons.addWidget(self.rtl_button)
        self.rtl_all_button = QPushButton("RTL ALL")
        self.rtl_all_button.setToolTip("Fix RTL using Unicode controls in all included captions.")
        self.rtl_all_button.setEnabled(False)
        edit_buttons.addWidget(self.rtl_all_button)
        self.fixed_status_label = QLabel("Changes are staged until Save.")
        self.fixed_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        edit_buttons.addWidget(self.fixed_status_label, 1)
        fixed_layout.addLayout(edit_buttons)
        fixed_layout.addWidget(self.fixed_grid, 1)
        self.fixed_caption_label = QLabel("Edit selected My Subtitle caption")
        fixed_layout.addWidget(self.fixed_caption_label)
        self.fixed_caption_editor = CaptionTextEdit()
        self.fixed_caption_editor.setPlaceholderText(
            "Select one caption to edit it."
        )
        self.fixed_caption_editor.setFixedHeight(140)
        self.fixed_caption_editor.setEnabled(False)
        fixed_layout.addWidget(self.fixed_caption_editor)

        generated_pane = QWidget()
        generated_layout = QVBoxLayout(generated_pane)
        generated_layout.setContentsMargins(4, 4, 4, 4)
        self.generated_path_label = QLabel("Select a video to view its subtitle.")
        self.generated_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.generated_path_label.setWordWrap(True)
        self.generated_path_label.setFixedHeight(38)
        generated_layout.addWidget(self.generated_path_label)
        generated_actions = QHBoxLayout()
        self.process_caption_button = QPushButton("Process selected captions")
        self.process_caption_button.setEnabled(False)
        self.process_caption_button.setToolTip(
            "Reprocess selected generated captions with the current OCR and AI settings."
        )
        generated_actions.addWidget(self.process_caption_button)
        self.select_bad_captions_button = QPushButton("Select bad captions")
        self.select_bad_captions_button.setEnabled(False)
        self.select_bad_captions_button.setToolTip(
            "Select generated captions marked OCR UNCERTAIN, excluding deleted or edited "
            "My Subtitle rows. Replaces the current selection."
        )
        generated_actions.addWidget(self.select_bad_captions_button)
        self.copy_generated_button = QPushButton("Populate ➤")
        self.copy_generated_button.setEnabled(False)
        self.copy_generated_button.setToolTip(
            "Copy selected generated captions into the corresponding My Subtitle rows."
        )
        self.copy_status_label = QLabel("Select a cue to copy it to My Subtitle.")
        self.copy_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        generated_actions.addWidget(self.copy_status_label, 1)
        generated_actions.addWidget(self.copy_generated_button)
        generated_layout.addLayout(generated_actions)
        generated_layout.addWidget(self.generated_grid, 1)
        self.generated_crop_label = QLabel("OCR crop for selected caption")
        generated_layout.addWidget(self.generated_crop_label)
        self.generated_crop_preview = CropPreview()
        self.generated_crop_preview.setFixedHeight(140)
        generated_layout.addWidget(self.generated_crop_preview)
        player_pane = QWidget()
        player_layout = QVBoxLayout(player_pane)
        player_layout.setContentsMargins(4, 4, 4, 4)
        self.video_widget = ClickableVideoWidget(player_pane)
        self.video_widget.setMinimumHeight(180)
        player_layout.addWidget(self.video_widget, 1)
        controls = QHBoxLayout()
        self.play_pause_button = QPushButton()
        self.play_pause_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.play_pause_button.setToolTip("Play")
        self.play_pause_button.setAccessibleName("Play")
        self.stop_playback_button = QPushButton()
        self.stop_playback_button.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.stop_playback_button.setToolTip("Stop")
        self.stop_playback_button.setAccessibleName("Stop")
        self.play_pause_button.setEnabled(False)
        self.stop_playback_button.setEnabled(False)
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setRange(0, 0)
        self.position_slider.setMinimumWidth(120)
        self.media_time_label = QLabel("00:00 / 00:00")
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(60)
        self.volume_slider.setMaximumWidth(110)
        controls.addWidget(self.play_pause_button)
        controls.addWidget(self.stop_playback_button)
        controls.addWidget(self.position_slider, 1)
        controls.addWidget(self.media_time_label)
        self.autoselect_my_subtitle = QCheckBox("Autoselect My Subtitle")
        self.autoselect_my_subtitle.setChecked(False)
        controls.addWidget(self.autoselect_my_subtitle)
        controls.addWidget(QLabel("Volume"))
        controls.addWidget(self.volume_slider)
        player_layout.addLayout(controls)
        self.media_status_label = QLabel("Select a video to play.")
        player_layout.addWidget(self.media_status_label)

        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(self.volume_slider.value() / 100)
        self.media_player.setAudioOutput(self.audio_output)
        self.media_player.setVideoSink(self.video_widget.video_sink)

        self.workspace = QMainWindow(main_root)
        self.workspace.setObjectName("workspace")
        self.workspace.setWindowFlags(Qt.Widget)
        self.workspace.setDockNestingEnabled(True)
        self.workspace.setDockOptions(
            QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AnimatedDocks
        )
        generated_scroll = QScrollArea()
        generated_scroll.setWidgetResizable(True)
        generated_scroll.setWidget(generated_pane)
        generated_scroll.setMinimumWidth(220)
        fixed_scroll = QScrollArea()
        fixed_scroll.setWidgetResizable(True)
        fixed_scroll.setWidget(fixed_pane)
        fixed_scroll.setMinimumWidth(220)
        self.subtitle_scroll_areas = (generated_scroll, fixed_scroll)
        self.workspace_docks = {
            "OCR Controls": WorkspaceDock("OCR Controls", left_scroll, self.workspace),
            "Video Player": WorkspaceDock("Video Player", player_pane, self.workspace),
            "Generated Subtitle": WorkspaceDock("Generated Subtitle", generated_scroll, self.workspace),
            "My Subtitle": WorkspaceDock("My Subtitle", fixed_scroll, self.workspace),
            "Log": WorkspaceDock("Log", log_pane, self.workspace),
        }
        controls_dock = self.workspace_docks["OCR Controls"]
        player_dock = self.workspace_docks["Video Player"]
        generated_dock = self.workspace_docks["Generated Subtitle"]
        fixed_dock = self.workspace_docks["My Subtitle"]
        self.log_dock = self.workspace_docks["Log"]
        self.workspace.addDockWidget(Qt.LeftDockWidgetArea, controls_dock)
        self.workspace.addDockWidget(Qt.RightDockWidgetArea, player_dock)
        self.workspace.splitDockWidget(player_dock, generated_dock, Qt.Vertical)
        self.workspace.splitDockWidget(generated_dock, fixed_dock, Qt.Horizontal)
        self.workspace.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        for dock in self.workspace_docks.values():
            self.window_menu.addAction(dock.toggleViewAction())
        self.workspace.resizeDocks([controls_dock, player_dock], [820, 1100], Qt.Horizontal)
        self.workspace.resizeDocks([player_dock, generated_dock], [400, 560], Qt.Vertical)
        self.workspace_layouts: dict[str, QByteArray] = {}
        self.active_layout = "OCR"
        self.register_workspace_layout("OCR", self.workspace.saveState())
        self.layout_tabs.currentChanged.connect(self._layout_tab_changed)
        main_layout.addWidget(self.workspace, 1)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(QSizeGrip(main_root))
        main_layout.addLayout(footer)
        self.setCentralWidget(main_root)

    def register_workspace_layout(self, name: str, state: QByteArray) -> None:
        if name in self.workspace_layouts:
            raise ValueError(f"Workspace layout already exists: {name}")
        self.workspace_layouts[name] = QByteArray(state)

    def activate_workspace_layout(self, name: str) -> None:
        if name == self.active_layout:
            return
        previous = self.active_layout
        self.workspace_layouts[previous] = self.workspace.saveState()
        if not self.workspace.restoreState(self.workspace_layouts[name]):
            self.workspace.restoreState(self.workspace_layouts[previous])
            QMessageBox.warning(self, "Layout", f"Could not restore the {name} workspace layout.")
            return
        self.active_layout = name
        for index in range(self.layout_tabs.count()):
            if self.layout_tabs.tabText(index) == name:
                blocked = self.layout_tabs.blockSignals(True)
                self.layout_tabs.setCurrentIndex(index)
                self.layout_tabs.blockSignals(blocked)
                break

    def _layout_tab_changed(self, index: int) -> None:
        name = self.layout_tabs.tabText(index)
        if name in self.workspace_layouts:
            self.activate_workspace_layout(name)
        else:
            QMessageBox.information(self, "Layout", f"{name} is not yet available.")
        if name != self.active_layout:
            for active_index in range(self.layout_tabs.count()):
                if self.layout_tabs.tabText(active_index) == self.active_layout:
                    blocked = self.layout_tabs.blockSignals(True)
                    self.layout_tabs.setCurrentIndex(active_index)
                    self.layout_tabs.blockSignals(blocked)
                    break

    def _make_editor_pane(self, title: str, editable: bool):
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["#", "Start", "End", "Caption", "Select"])
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.setWordWrap(True)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(
            QAbstractItemView.EditKeyPressed
            if editable
            else QAbstractItemView.NoEditTriggers
        )
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        table.horizontalHeader().moveSection(4, 0)
        table.setColumnWidth(0, 42)
        table.setColumnWidth(1, 105)
        table.setColumnWidth(2, 105)
        table.setColumnWidth(3, 300)
        table.setColumnWidth(4, 48)
        table.setItemDelegateForColumn(3, CaptionDelegate(table))
        return table, QLabel(title)

    def _connect_ui(self) -> None:
        self.project_browse.clicked.connect(self.choose_project)
        self.project_file_browse.clicked.connect(self.choose_project_file)
        for key, button in self.folder_browse_buttons.items():
            button.clicked.connect(lambda _checked=False, folder_key=key: self.choose_project_folder(folder_key))
        self.refresh_button.clicked.connect(self.refresh_videos)
        self.project_edit.editingFinished.connect(self.project_root_changed)
        self.import_subtitle_action.triggered.connect(self.import_my_subtitle)
        self.export_subtitle_action.triggered.connect(self.export_my_subtitle)
        self.new_project_action.triggered.connect(self.new_project)
        self.open_project_action.triggered.connect(self.open_project)
        self.project_settings_action.triggered.connect(self.open_project_settings)
        self.ocr_options_action.triggered.connect(self.open_ocr_options)
        self.training_options_action.triggered.connect(self.open_training_options)
        self.about_action.triggered.connect(self.show_about)
        self.title_bar.dark_toggle.toggled.connect(self.set_dark_mode)
        self.video_table.currentCellChanged.connect(self._video_selection_changed)
        self.video_widget.clicked.connect(self.toggle_video_playback)
        self.play_pause_button.clicked.connect(self.toggle_video_playback)
        self.stop_playback_button.clicked.connect(self.stop_video_playback)
        self.position_slider.sliderMoved.connect(self.media_player.setPosition)
        self.volume_slider.valueChanged.connect(
            lambda value: self.audio_output.setVolume(value / 100)
        )
        self.autoselect_my_subtitle.toggled.connect(
            lambda checked: self._update_player_subtitle(self.media_player.position())
            if checked else None
        )
        self.media_player.durationChanged.connect(self._player_duration_changed)
        self.media_player.positionChanged.connect(self._player_position_changed)
        self.media_player.playbackStateChanged.connect(
            self._player_playback_state_changed
        )
        self.media_player.mediaStatusChanged.connect(
            self._player_media_status_changed
        )
        self.media_player.errorOccurred.connect(self._player_error)
        self.fixed_caption_editor.textChanged.connect(
            self.on_fixed_caption_text_changed
        )
        self.generated_grid.currentCellChanged.connect(
            lambda row, _column, *_: self._sync_editor_selection(self.fixed_grid, row)
        )
        self.fixed_grid.currentCellChanged.connect(
            lambda row, _column, *_: self._sync_editor_selection(self.generated_grid, row)
        )
        for table in (self.generated_grid, self.fixed_grid):
            table.itemSelectionChanged.connect(lambda grid=table: self._caption_selection_changed(grid))
            table.horizontalHeader().sectionResized.connect(lambda *_: self._align_editor_rows())
        for area in (*self.subtitle_scroll_areas, self.generated_grid, self.fixed_grid):
            area.horizontalScrollBar().rangeChanged.connect(
                lambda *_: QTimer.singleShot(0, self._sync_subtitle_scrollbars)
            )
        generated_scroll, fixed_scroll = self.subtitle_scroll_areas
        generated_scroll.verticalScrollBar().valueChanged.connect(fixed_scroll.verticalScrollBar().setValue)
        fixed_scroll.verticalScrollBar().valueChanged.connect(generated_scroll.verticalScrollBar().setValue)
        self.generated_grid.verticalScrollBar().valueChanged.connect(
            self.fixed_grid.verticalScrollBar().setValue
        )
        self.fixed_grid.verticalScrollBar().valueChanged.connect(
            self.generated_grid.verticalScrollBar().setValue
        )
        self.copy_generated_button.clicked.connect(self.copy_generated_to_fixed)
        self.process_caption_button.clicked.connect(lambda: self.start_batch("caption"))
        self.select_bad_captions_button.clicked.connect(self.select_bad_captions)
        self.output_format.currentIndexChanged.connect(self.refresh_videos)
        self.output_project.toggled.connect(self.output_location_changed)
        self.output_next_to.toggled.connect(self.output_location_changed)
        self.select_all_button.clicked.connect(lambda: self._check_videos(True))
        self.select_none_button.clicked.connect(lambda: self._check_videos(False))
        self.select_missing_button.clicked.connect(self.select_missing_videos)
        self.crop_button.clicked.connect(self.pick_crop)
        self.engine.currentIndexChanged.connect(self._apply_engine_state)
        self.reocr_flagged.toggled.connect(self._apply_engine_state)
        self.engine_settings_button.clicked.connect(self.open_settings)
        self.surya_settings_button.clicked.connect(self.open_settings)
        self.reocr_settings_button.clicked.connect(self.open_settings)
        self.glossary_browse.clicked.connect(self.choose_glossary)
        self.glossary_clear.clicked.connect(self.glossary.clear)
        self.llm_correct.toggled.connect(self._apply_llm_state)
        self.new_version.toggled.connect(self._new_version_toggled)
        self.resume_existing.toggled.connect(self._resume_existing_toggled)
        self.training_browse.clicked.connect(self.choose_training_folder)
        self.training_dir.editingFinished.connect(self.save_training_folder)
        self.training_advanced_button.clicked.connect(self.open_settings)
        self.build_dataset_button.clicked.connect(self.build_training_dataset)
        self.learn_button.clicked.connect(self.learn_from_subtitles)
        self.run_button.clicked.connect(lambda: self.start_batch())
        self.run_from_position_button.clicked.connect(lambda: self.start_batch("position"))
        self.stop_button.clicked.connect(self.stop_batch)
        self.log_button.clicked.connect(self.show_log)
        self.clear_log_button.clicked.connect(self.log.clear)
        self.save_fixed_button.clicked.connect(lambda: self.save_fixed(show_errors=True))
        self.reload_fixed_button.clicked.connect(self.reload_fixed)
        self.style_fixed_button.clicked.connect(self.edit_subtitle_style)
        self.delete_fixed_button.clicked.connect(self.delete_fixed_cue)
        self.rtl_button.clicked.connect(self.fix_selected_rtl)
        self.rtl_all_button.clicked.connect(self.fix_all_rtl)
        self.fixed_grid.cellChanged.connect(self.on_fixed_cell_changed)
        self.fixed_grid.cellClicked.connect(self._fixed_cell_clicked)
        self.generated_grid.cellDoubleClicked.connect(
            lambda row, _column: self.open_video_at_caption(row, from_generated=True)
        )
        self.fixed_grid.cellDoubleClicked.connect(
            lambda row, _column: self.open_video_at_caption(row, from_generated=False)
        )
        self._apply_llm_state()
        self._resume_existing_toggled(self.resume_existing.isChecked())

    def _new_version_toggled(self, checked: bool) -> None:
        if checked and self.resume_existing.isChecked():
            self.resume_existing.setChecked(False)

    def _resume_existing_toggled(self, checked: bool) -> None:
        if checked and self.new_version.isChecked():
            self.new_version.setChecked(False)

    def _apply_engine_state(self) -> None:
        engine = self.engine.currentData()
        self.engine_settings_button.setVisible(engine == "openai")
        self.surya_settings_button.setVisible(engine == "surya")
        self.reocr_flagged.setEnabled(engine != "openai")
        self.reocr_settings_button.setVisible(
            self.reocr_flagged.isChecked() and engine != "openai"
        )

    def _apply_llm_state(self) -> None:
        enabled = self.llm_correct.isChecked()
        for widget in (self.llm_model, self.llm_host, self.glossary, self.glossary_browse, self.glossary_clear):
            widget.setEnabled(enabled)

    def open_project_settings(self, new_project: bool = False) -> bool:
        if not self._confirm_unsaved_changes():
            return False
        discarded_dirty = self.fixed_dirty
        self.fixed_dirty = False
        try:
            snapshot = self._collect_project_settings()
        except ValueError:
            snapshot = dict(self.settings)
        snapshot_file = self._project_file()
        if new_project:
            defaults = default_project_settings(application_root())
            self._apply_project_settings(
                defaults, project_settings_path(application_root())
            )
            self.project_edit.clear()
            self.project_name_edit.clear()
            self.project_file_edit.clear()
            for edit in self.folder_edits.values():
                edit.clear()
            self.training_dir.clear()
            self._last_project_root = None
        accepted = self.project_dialog.exec() == QDialog.DialogCode.Accepted
        if not accepted:
            self._apply_project_settings(snapshot, snapshot_file)
            self.fixed_dirty = discarded_dirty
        return accepted

    def accept_project_settings(self) -> None:
        root_text = self.project_edit.text().strip().strip('"')
        if not root_text:
            QMessageBox.warning(self, "Project Settings", "Choose a project folder.")
            return
        root = Path(root_text).expanduser().resolve()
        self.project_edit.setText(str(root))
        if not self.project_name_edit.text().strip():
            self.project_name_edit.setText(root.name or "Project")
        if not self.project_file_edit.text().strip():
            try:
                self.project_file_edit.setText(
                    str(project_settings_path(root, self.project_name_edit.text()))
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Project Settings", str(exc))
                return
        for key, default_folder in PROJECT_FOLDER_KEYS.items():
            if not self.folder_edits[key].text().strip():
                self.folder_edits[key].setText(str(root / default_folder))
        self.training_dir.setText(self.folder_edits["TrainingDataDir"].text())
        self._project_settings_load_failed = False
        try:
            values = self._collect_project_settings()
            source = self._project_file()
            target = source.with_name(project_json_filename(values["ProjectName"]))
            new_project = (
                not source.exists() and not target.exists()
                and not any(path.is_file() for path in root.glob(f"*{PROJECT_FILE_SUFFIX}"))
            )
            if new_project:
                for key in PROJECT_FOLDER_KEYS:
                    Path(values[key]).mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Project settings", f"Could not prepare project folders:\n{exc}")
            return
        if not self._save_project_settings():
            return
        path = self._project_file()
        self._active_project = path
        self._last_project_root = root
        self._startup_project_pending = False
        if self.project_override is None:
            self._save_settings()
        self.refresh_videos()
        self.project_dialog.accept()
        if new_project:
            choice = QMessageBox.question(
                self, "Project files created",
                "Project files created. Only video files in the Videos folder will be shown and processed. "
                "Would you like to search and move any video file to the Videos folder?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if choice == QMessageBox.Yes:
                try:
                    moved = move_project_root_videos(root, Path(values["VideosFolder"]))
                    details = "\n".join(
                        name if name == destination else f"{name} → {destination}"
                        for name, destination in moved
                    )
                    QMessageBox.information(
                        self, "Move videos",
                        f"Moved {len(moved)} video file(s)." + (f"\n\n{details}" if details else ""),
                    )
                except OSError as exc:
                    QMessageBox.warning(
                        self, "Move videos",
                        f"Video moving stopped. Files already moved remain in the Videos folder.\n\n{exc}",
                    )
                self.refresh_videos()

    def new_project(self, _checked: bool = False) -> None:
        self.open_project_settings(new_project=True)

    def open_project(self, _checked: bool = False) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Zimbo project",
            str(self._project_file()),
            "Zimbo project (*.json);;JSON files (*.json)",
        )
        if not path:
            return
        if not self._confirm_unsaved_changes():
            return
        project_file = Path(path)
        try:
            values = load_project_settings(project_file)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(
                self, "Open Project", f"Could not load project file:\n{project_file}\n\n{exc}"
            )
            return
        self.fixed_dirty = False
        self._apply_project_settings(values, project_file)
        self._startup_project_pending = False
        if self.project_override is None:
            self._save_settings()
        self.refresh_videos()

    def open_ocr_options(self, _checked: bool = False) -> None:
        snapshot = self._collect_project_settings()
        if self.ocr_dialog.exec() != QDialog.DialogCode.Accepted:
            self._apply_project_settings(snapshot, self._project_file())

    def accept_ocr_options(self) -> None:
        if self._save_project_settings():
            if self.project_override is None:
                self._save_settings()
            self.ocr_dialog.accept()

    def open_training_options(self, _checked: bool = False) -> None:
        snapshot = self._collect_project_settings()
        if self.training_dialog.exec() != QDialog.DialogCode.Accepted:
            self._apply_project_settings(snapshot, self._project_file())

    def accept_training_options(self) -> None:
        self.folder_edits["TrainingDataDir"].setText(self.training_dir.text().strip())
        if self._save_project_settings():
            if self.project_override is None:
                self._save_settings()
            self.training_dialog.accept()

    def _base(self) -> Path:
        return Path(self.project_edit.text().strip().strip('"')).expanduser().resolve()

    def _project_file(self) -> Path:
        text = self.project_file_edit.text().strip().strip('"')
        value = (
            Path(text).expanduser()
            if text
            else project_settings_path(self._base(), self.project_name_edit.text())
        )
        if not value.is_absolute():
            value = self._base() / value
        return value.resolve()

    def _project_folders(self) -> dict[str, Path]:
        folders = {}
        for key, default_folder in PROJECT_FOLDER_KEYS.items():
            value = Path(self.folder_edits[key].text().strip().strip('"')).expanduser()
            if not value.is_absolute():
                value = self._base() / value
            folders[default_folder] = value.resolve()
        return folders

    def _collect_project_settings(self) -> dict:
        base_text = self.project_edit.text().strip().strip('"')
        if not base_text:
            raise ValueError("Choose a project folder.")
        base = Path(base_text).expanduser().resolve()
        values = dict(self.settings)
        values["ProjectFolder"] = str(base)
        project_name = self.project_name_edit.text().strip()
        project_json_filename(project_name)
        values["ProjectName"] = project_name
        values["ProjectFile"] = str(self._project_file())
        for key, default_folder in PROJECT_FOLDER_KEYS.items():
            value_text = self.folder_edits[key].text().strip().strip('"')
            value = Path(value_text).expanduser() if value_text else base / default_folder
            if not value.is_absolute():
                value = base / value
            value = value.resolve()
            if not is_within_project(value, base):
                raise ValueError(f"{key} must be inside the project folder.")
            values[key] = str(value)
        values.update(
            {
                "SubtitleOutputMode": (
                    "next_to_video" if self.output_next_to.isChecked() else "project"
                ),
                "OutputFormat": self.output_format.currentText(),
                "Engine": self.engine.currentData(),
                "Language": self.language.currentData(),
                "ConsensusFrames": self.consensus.value(),
                "Fps": self.fps.value(),
                "LimitSegments": self.limit_segments.value(),
                "NewVersion": self.new_version.isChecked(),
                "ResumeExisting": self.resume_existing.isChecked(),
                "LlmCorrect": self.llm_correct.isChecked(),
                "LlmModel": self.llm_model.text().strip(),
                "LlmHost": self.llm_host.text().strip(),
                "Glossary": self.glossary.text().strip(),
                "ReocrFlagged": self.reocr_flagged.isChecked(),
                "CollectTrainingData": self.training_collect.isChecked(),
            }
        )
        return values

    def _apply_project_settings(self, values: dict, project_file: Path) -> None:
        app_values = {
            key: self.settings[key]
            for key in APP_SETTING_KEYS
            if key in self.settings
        }
        root = Path(values.get("ProjectFolder") or project_file.parent).expanduser().resolve()
        applied = default_project_settings(root)
        applied.update(values)
        applied["ProjectFolder"] = str(root)
        applied["ProjectFile"] = str(project_file.resolve())
        self.settings.clear()
        self.settings.update(app_values)
        self.settings.update(applied)
        self.project_edit.setText(str(root))
        self.project_name_edit.setText(str(applied["ProjectName"]))
        self.project_file_edit.setText(str(project_file.resolve()))
        for key in PROJECT_FOLDER_KEYS:
            self.folder_edits[key].setText(str(applied[key]))
        self.output_project.setChecked(applied["SubtitleOutputMode"] == "project")
        self.output_next_to.setChecked(applied["SubtitleOutputMode"] == "next_to_video")
        self.output_format.setCurrentText(applied["OutputFormat"])
        self.engine.setCurrentIndex(max(0, self.engine.findData(applied["Engine"])))
        self.language.setCurrentIndex(max(0, self.language.findData(applied["Language"])))
        self.consensus.setValue(int(applied["ConsensusFrames"]))
        self.fps.setValue(float(applied["Fps"]))
        self.limit_segments.setValue(int(applied["LimitSegments"]))
        self.new_version.setChecked(
            bool(applied["NewVersion"]) and not bool(applied["ResumeExisting"])
        )
        self.resume_existing.setChecked(bool(applied["ResumeExisting"]))
        self.llm_correct.setChecked(bool(applied["LlmCorrect"]))
        self.llm_model.setText(str(applied["LlmModel"]))
        self.llm_host.setText(str(applied["LlmHost"]))
        self.glossary.setText(str(applied["Glossary"]))
        self.reocr_flagged.setChecked(bool(applied["ReocrFlagged"]))
        self.training_collect.setChecked(bool(applied["CollectTrainingData"]))
        self.training_dir.setText(str(applied["TrainingDataDir"]))
        self.project_label.setText(
            f"Project: {applied['ProjectName']}  —  {root}"
        )
        self.title_bar.set_project_name(str(applied["ProjectName"]))
        self._active_project = project_file.resolve()
        self._last_project_root = root
        self._project_settings_load_failed = False
        self._apply_engine_state()
        self._apply_llm_state()

    def _apply_dark_mode(self, enabled: bool) -> None:
        app = QApplication.instance()
        if app is None:
            return
        palette = app.style().standardPalette()
        if enabled:
            palette.setColor(QPalette.ColorRole.Window, QColor("#202124"))
            palette.setColor(QPalette.ColorRole.WindowText, QColor("#d7dbe0"))
            palette.setColor(QPalette.ColorRole.Base, QColor("#202328"))
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#292d33"))
            palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#343a42"))
            palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#d7dbe0"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#d7dbe0"))
            palette.setColor(QPalette.ColorRole.Button, QColor("#363b43"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#d7dbe0"))
            palette.setColor(QPalette.ColorRole.BrightText, QColor("#f2f4f7"))
            palette.setColor(QPalette.ColorRole.Highlight, QColor("#496b8c"))
            palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#f2f4f7"))
            palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#939ba5"))
            app.setStyleSheet(
                """
                QWidget { background-color: #25282d; color: #d7dbe0; }
                QLabel { background-color: transparent; }
                QLineEdit, QTextEdit, QPlainTextEdit, QComboBox,
                QSpinBox, QDoubleSpinBox, QTableWidget, QTableView {
                    background-color: #202328;
                    color: #d7dbe0;
                    border: 1px solid #454b54;
                    selection-background-color: #496b8c;
                    selection-color: #f2f4f7;
                }
                QTableWidget, QTableView {
                    alternate-background-color: #292d33;
                }
                QComboBox::drop-down { border: 0; width: 22px; }
                QComboBox QAbstractItemView {
                    background-color: #292d33;
                    color: #d7dbe0;
                    selection-background-color: #496b8c;
                }
                QPushButton, QToolButton {
                    background-color: #363b43;
                    color: #d7dbe0;
                    border: 1px solid #4a515b;
                    border-radius: 3px;
                    padding: 4px 8px;
                }
                QPushButton:hover, QToolButton:hover { background-color: #424851; }
                QPushButton:pressed, QToolButton:pressed { background-color: #303e4d; }
                QPushButton:disabled, QToolButton:disabled {
                    background-color: #2b2f35;
                    color: #858d97;
                    border-color: #3b4048;
                }
                QMenuBar, QMenu { background-color: #292d33; color: #d7dbe0; }
                QMenuBar::item:selected, QMenu::item:selected {
                    background-color: #496b8c;
                }
                QHeaderView::section {
                    background-color: #30353d;
                    color: #c8cdd4;
                    border: 1px solid #454b54;
                    padding: 4px;
                }
                QGroupBox {
                    background-color: #25282d;
                    border: 1px solid #454b54;
                    border-radius: 3px;
                    margin-top: 8px;
                    padding-top: 6px;
                }
                QGroupBox::title {
                    color: #c8cdd4;
                    subcontrol-origin: margin;
                    left: 8px;
                    padding: 0 3px;
                }
                QTableCornerButton::section {
                    background-color: #30353d;
                    border: 1px solid #454b54;
                }
                QCheckBox::indicator, QRadioButton::indicator {
                    background-color: #202328;
                    border: 1px solid #747d88;
                    width: 13px;
                    height: 13px;
                }
                QCheckBox::indicator:checked, QRadioButton::indicator:checked {
                    background-color: #6b91b5;
                    border-color: #6b91b5;
                }
                QProgressBar {
                    background-color: #202328;
                    color: #d7dbe0;
                    border: 1px solid #454b54;
                    text-align: center;
                }
                QProgressBar::chunk { background-color: #587d9f; }
                QScrollBar:vertical, QScrollBar:horizontal {
                    background-color: #25282d;
                    border: 0;
                    margin: 0;
                }
                QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
                    background-color: #505863;
                    border-radius: 4px;
                    min-height: 24px;
                    min-width: 24px;
                }
                QScrollBar::handle:hover { background-color: #626c78; }
                QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
                QToolTip {
                    background-color: #343a42;
                    color: #e0e4e9;
                    border: 1px solid #59616c;
                }
                QSplitter::handle { background-color: #3b4048; }
                """
            )
        else:
            app.setStyleSheet("")
        tab_text = "#e1e4e8" if enabled else "#25282d"
        tab_background = "#292d33" if enabled else "#f1f3f5"
        tab_selected = "#3e5e7d" if enabled else "#cbdff3"
        tab_hover = "#424851" if enabled else "#e1e9f1"
        tab_border = "#59616c" if enabled else "#adb8c3"
        self.layout_tabs.setStyleSheet(
            f"QTabBar {{ background: {tab_background}; }}"
            "QTabBar::tab {"
            f"color: {tab_text}; background: {tab_background};"
            f"border: 1px solid {tab_border};"
            "padding: 4px 12px;"
            "}"
            f"QTabBar::tab:hover {{ background: {tab_hover}; }}"
            f"QTabBar::tab:selected {{ background: {tab_selected}; }}"
        )
        separator = "#707984" if enabled else "#9099a3"
        separator_hover = "#95a6b8" if enabled else "#617d98"
        self.workspace.setStyleSheet(
            "QMainWindow#workspace::separator {"
            f"background: {separator}; width: 2px; height: 2px;"
            "}"
            "QMainWindow#workspace::separator:hover {"
            f"background: {separator_hover};"
            "}"
        )
        app.setPalette(palette)
        self.title_bar.set_dark_mode(enabled)
        self.title_bar.dark_toggle.blockSignals(True)
        self.title_bar.dark_toggle.setChecked(enabled)
        self.title_bar.dark_toggle.blockSignals(False)

    def set_dark_mode(self, enabled: bool) -> None:
        self.settings["DarkMode"] = enabled
        self._apply_dark_mode(enabled)
        if self.project_override is None:
            self._save_settings()

    def show_about(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("About Zimbo")
        dialog.setModal(True)
        dialog.resize(480, 440)
        layout = QVBoxLayout(dialog)
        image = QLabel(dialog)
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(str(resource_path("Zimbo_About.png")))
        image.setPixmap(
            pixmap.scaled(
                QSize(340, 230),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        layout.addWidget(image)
        details = QLabel(dialog)
        details.setAlignment(Qt.AlignmentFlag.AlignCenter)
        details.setWordWrap(True)
        details.setOpenExternalLinks(True)
        commit_url = f"{__github_url__}/commit/{__commit__}"
        details.setText(
            f"<b style='font-size: 18px;'>Zimbo {__version__}</b><br>"
            "Intelligent Subtitle Workstation<br><br>"
            f"GitHub project: <a href='{__github_url__}'>{__github_url__}</a><br>"
            f"Previous GitHub commit: <a href='{commit_url}'>{__commit__}</a> "
            f"[{__commit_date__}]<br><br>"
            "Created by Mano Dory"
        )
        layout.addWidget(details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, dialog)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.exec()

    def _output_folder(self, video_dir: Path) -> Path:
        if self.output_next_to.isChecked():
            return video_dir
        return self._project_folders()["subtitles"]

    def output_location_changed(self) -> None:
        self.refresh_videos()

    def choose_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose project folder", self.project_edit.text())
        if path:
            self.project_edit.setText(str(Path(path).expanduser().resolve()))
            self.project_root_changed()

    def choose_project_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Choose project file",
            self.project_file_edit.text()
            or str(
                project_settings_path(
                    self._base(), self.project_name_edit.text()
                )
            ),
            "Zimbo project (*.json);;JSON files (*.json)",
        )
        if path:
            if not path.lower().endswith(".json"):
                path += ".json"
            self.project_file_edit.setText(str(Path(path).expanduser().resolve()))

    def choose_project_folder(self, key: str) -> None:
        edit = self.folder_edits[key]
        path = QFileDialog.getExistingDirectory(
            self, "Choose project folder", edit.text() or str(self._base())
        )
        if path:
            edit.setText(str(Path(path).expanduser().resolve()))
            if key == "TrainingDataDir":
                self.training_dir.setText(edit.text())

    def project_root_changed(self) -> None:
        text = self.project_edit.text().strip().strip('"')
        if not text:
            return
        new_root = Path(text).expanduser().resolve()
        self.project_edit.setText(str(new_root))
        old_root = self._last_project_root
        if old_root == new_root:
            return
        project_name = self.project_name_edit.text().strip()
        if not project_name:
            project_name = new_root.name or "Project"
            self.project_name_edit.setText(project_name)
        try:
            filename = project_json_filename(project_name)
        except ValueError:
            filename = project_json_filename(new_root.name or "Project")
        for key, default_folder in PROJECT_FOLDER_KEYS.items():
            edit = self.folder_edits[key]
            current = Path(edit.text().strip().strip('"')).expanduser()
            if not current.is_absolute() or is_within_project(current, old_root or new_root):
                relative = (
                    current.resolve().relative_to(old_root)
                    if old_root and current.is_absolute() and is_within_project(current, old_root)
                    else Path(default_folder)
                )
                edit.setText(str(new_root / relative))
        file_text = self.project_file_edit.text().strip().strip('"')
        if not file_text:
            self.project_file_edit.setText(str(new_root / filename))
        else:
            previous_file = Path(file_text).expanduser()
            if not previous_file.is_absolute():
                previous_file = (old_root or new_root) / previous_file
            if old_root and is_within_project(previous_file, old_root):
                try:
                    relative_parent = previous_file.resolve().parent.relative_to(old_root)
                except ValueError:
                    relative_parent = Path()
                self.project_file_edit.setText(
                    str(new_root / relative_parent / filename)
                )
            else:
                self.project_file_edit.setText(
                    str(previous_file.parent / filename)
                )
        if "TrainingDataDir" in self.folder_edits:
            self.training_dir.setText(self.folder_edits["TrainingDataDir"].text())
        self._last_project_root = new_root

    def choose_glossary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose glossary", "", "Text files (*.txt);;All files (*)")
        if path:
            self.glossary.setText(str(Path(path).expanduser().resolve()))

    def choose_training_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose training-data folder", self.training_dir.text())
        if path:
            if not is_within_project(Path(path), self._base()):
                QMessageBox.warning(
                    self, "Training data folder",
                    "Choose a folder inside the selected project folder.",
                )
                return
            normalized = str(Path(path).expanduser().resolve())
            self.training_dir.setText(normalized)
            self.folder_edits["TrainingDataDir"].setText(normalized)

    def save_training_folder(self) -> None:
        path = Path(self.training_dir.text().strip()).expanduser()
        if not is_within_project(path, self._base()):
            QMessageBox.warning(
                self, "Training data folder",
                "Choose a folder inside the selected project folder.",
            )
            self.training_dir.setText(str(self._project_folders()["training_data"]))
        self.folder_edits["TrainingDataDir"].setText(self.training_dir.text())

    def refresh_videos(self) -> None:
        folders = self._project_folders()
        selected_path = self._selected_video_path()
        self.run_output_paths.clear()
        self.video_table.blockSignals(True)
        self.video_table.setRowCount(0)
        if folders["videos"].is_dir():
            videos = sorted(
                (path for path in folders["videos"].iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
                key=lambda path: path.name.casefold(),
            )
            self.video_table.setRowCount(len(videos))
            for row, path in enumerate(videos):
                crop_exists = (folders["crops"] / f"{path.stem}.txt").is_file()
                output_folder = self._output_folder(path.parent)
                suffix = self.output_format.currentText().lower()
                subtitle_exists = latest_versioned_file(output_folder, path.stem, suffix) is not None
                log_exists = (folders["logs"] / f"{path.stem}.log").is_file()
                name = QTableWidgetItem(path.name)
                name.setData(Qt.UserRole, str(path))
                name.setFlags(name.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                name.setCheckState(Qt.Checked if not subtitle_exists else Qt.Unchecked)
                self.video_table.setItem(row, 0, name)
                for col, value in enumerate(("Yes" if crop_exists else "No", "Yes" if subtitle_exists else "No", "Yes" if log_exists else "No"), start=1):
                    item = QTableWidgetItem(value)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    self.video_table.setItem(row, col, item)
        self.video_table.blockSignals(False)
        if selected_path:
            for row in range(self.video_table.rowCount()):
                item = self.video_table.item(row, 0)
                if Path(item.data(Qt.UserRole)) == selected_path:
                    self.video_table.setCurrentCell(row, 0)
                    self.video_table.selectRow(row)
                    break
        if self.video_table.currentRow() < 0 and self.video_table.rowCount():
            self.video_table.selectRow(0)
        if not self.training_dir.text().strip():
            self.training_dir.setText(str(folders["training_data"]))
        self.update_editor()

    def _selected_video_path(self) -> Path | None:
        row = self.video_table.currentRow()
        if row < 0:
            return None
        item = self.video_table.item(row, 0)
        if not item:
            return None
        value = item.data(Qt.UserRole)
        return Path(value) if value else None

    def _video_selection_changed(self, *_args) -> None:
        if self.batch_process is not None and not self._selecting_batch_video:
            self.follow_batch_video = False
        self.update_editor()

    def _checked_videos(self) -> list[Path]:
        paths = []
        for row in range(self.video_table.rowCount()):
            item = self.video_table.item(row, 0)
            if item and item.checkState() == Qt.Checked:
                paths.append(Path(item.data(Qt.UserRole)))
        return paths

    def _require_python(self, action: str) -> bool:
        error = python_runtime_error(self.python)
        if error:
            QMessageBox.critical(self, action, error)
            return False
        return True

    def _check_videos(self, checked: bool) -> None:
        for row in range(self.video_table.rowCount()):
            self.video_table.item(row, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def select_missing_videos(self) -> None:
        for row in range(self.video_table.rowCount()):
            missing = self.video_table.item(row, 2).text() == "No"
            self.video_table.item(row, 0).setCheckState(Qt.Checked if missing else Qt.Unchecked)

    def _selected_output_path(self, video: Path) -> Path | None:
        if video.name in self.run_output_paths:
            return self.run_output_paths[video.name]
        folder = self._output_folder(video.parent)
        return latest_subtitle(folder, video.stem, self.output_format.currentText().lower())

    def _load_selected_video(self, video: Path | None) -> None:
        if video == self.current_player_video:
            return
        self.current_player_video = video
        self.video_widget.set_subtitle("")
        self.video_widget._set_video_frame(QVideoFrame())
        self.media_player.stop()
        self.position_slider.setRange(0, 0)
        self.media_time_label.setText("00:00 / 00:00")
        if video is None:
            self.media_player.setSource(QUrl())
            self.media_status_label.setText("Select a video to play.")
            self.play_pause_button.setEnabled(False)
            self.stop_playback_button.setEnabled(False)
            return
        self.media_player.setSource(QUrl.fromLocalFile(str(video)))
        self.media_status_label.setText(f"Ready to play: {video.name}")
        self.play_pause_button.setEnabled(video.is_file())
        self.stop_playback_button.setEnabled(video.is_file())
        if not video.is_file():
            self.media_status_label.setText(f"Video file not found: {video}")

    def toggle_video_playback(self) -> None:
        if (
            self.media_player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        ):
            self.media_player.pause()
            return
        duration = self.media_player.duration()
        if duration and self.media_player.position() >= duration:
            self.media_player.setPosition(0)
        self.media_player.play()

    def stop_video_playback(self) -> None:
        self.media_player.stop()
        self.media_player.setPosition(0)
        self._update_player_subtitle(0)

    def _player_duration_changed(self, duration: int) -> None:
        self.position_slider.setRange(0, duration)
        self._update_media_time_label(self.media_player.position(), duration)

    def _player_position_changed(self, position: int) -> None:
        if not self.position_slider.isSliderDown():
            self.position_slider.setValue(position)
        self._update_media_time_label(position, self.media_player.duration())
        self._update_player_subtitle(position)

    def _refresh_fixed_playback_entries(self) -> None:
        entries = []
        for row in range(self.fixed_grid.rowCount()):
            if row + 1 in self.deleted_cues:
                continue
            start_item = self.fixed_grid.item(row, 1)
            end_item = self.fixed_grid.item(row, 2)
            text_item = self.fixed_grid.item(row, 3)
            if start_item is None or end_item is None or text_item is None:
                continue
            text = text_item.text().strip()
            if not text or text == "[Deleted]":
                continue
            try:
                start = timestamp_to_seconds(start_item.text())
                end = timestamp_to_seconds(end_item.text())
            except ValueError as exc:
                self._append_log(f"Could not load My Subtitle playback cue {row + 1}: {exc}")
                continue
            if end > start:
                entries.append((start, end, text, row))
        self.fixed_playback_entries = entries
        self._update_player_subtitle(self.media_player.position())

    def _update_player_subtitle(self, position: int) -> None:
        position_seconds = position / 1000
        active_cue = next(
            (
                (caption, row)
                for start, end, caption, row in self.fixed_playback_entries
                if start <= position_seconds < end
            ),
            ("", -1),
        )
        text, row = active_cue
        self.video_widget.set_subtitle(text)
        if self.autoselect_my_subtitle.isChecked() and row >= 0:
            self._select_fixed_playback_cue(row)

    def _select_fixed_playback_cue(self, row: int) -> None:
        if row >= self.fixed_grid.rowCount() or self.fixed_grid.currentRow() == row:
            return
        self.fixed_grid.setCurrentCell(row, 0)
        self.fixed_grid.selectRow(row)
        self.fixed_grid.scrollToItem(
            self.fixed_grid.item(row, 0),
            QAbstractItemView.PositionAtCenter,
        )

    def _player_media_status_changed(
        self, status: QMediaPlayer.MediaStatus
    ) -> None:
        if self.pending_playback_seek is None or status not in {
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        }:
            return
        position = self.pending_playback_seek
        self.pending_playback_seek = None
        self.media_player.setPosition(position)
        self.media_player.play()

    def open_video_at_caption(self, row: int, from_generated: bool) -> None:
        video = self._selected_video_path()
        if video is None or not video.is_file():
            return
        source_table = self.generated_grid if from_generated else self.fixed_grid
        start_item = source_table.item(row, 1)
        if start_item is None:
            return
        try:
            position = int(timestamp_to_seconds(start_item.text()) * 1000)
        except ValueError as exc:
            self._append_log(f"Could not seek to subtitle cue: {exc}")
            return
        self.pending_playback_seek = position
        if video != self.current_player_video:
            self._load_selected_video(video)
            return
        status = self.media_player.mediaStatus()
        if status in {
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        }:
            self._player_media_status_changed(status)

    def _update_media_time_label(self, position: int, duration: int) -> None:
        def format_time(milliseconds: int) -> str:
            seconds = max(0, milliseconds // 1000)
            hours, seconds = divmod(seconds, 3600)
            minutes, seconds = divmod(seconds, 60)
            if hours:
                return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            return f"{minutes:02d}:{seconds:02d}"

        self.media_time_label.setText(
            f"{format_time(position)} / {format_time(duration)}"
        )

    def _player_playback_state_changed(
        self, state: QMediaPlayer.PlaybackState
    ) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_pause_button.setIcon(
            self.style().standardIcon(QStyle.SP_MediaPause if playing else QStyle.SP_MediaPlay)
        )
        self.play_pause_button.setToolTip("Pause" if playing else "Play")
        self.play_pause_button.setAccessibleName("Pause" if playing else "Play")

    def _player_error(
        self, _error: QMediaPlayer.Error, error_string: str
    ) -> None:
        self.media_status_label.setText(f"Playback error: {error_string}")

    def update_editor(self) -> None:
        video = self._selected_video_path()
        generated = self._selected_output_path(video) if video is not None else None
        if self.current_generated is not None and generated != self.current_generated:
            if not self._confirm_unsaved_changes():
                if self.current_player_video is not None:
                    self._select_video_by_name(self.current_player_video.name)
                return
        self._load_selected_video(video)
        if video is None:
            self._clear_editor("Select a video to view its subtitle.")
            return
        if generated is None:
            self._clear_editor(f"No subtitle output yet for {video.name}.")
            return
        try:
            if generated == self.current_generated and self.editor_loaded and self.current_fixed is not None:
                fixed = self.current_fixed
            else:
                preferred = load_my_subtitle_format(generated) if generated.suffix.lower() != ".ass" else None
                suffix = ".ass" if preferred == "ass" else generated.suffix
                fixed = generated.with_name(f"{generated.stem}_my{suffix}")
                if preferred and not fixed.is_file():
                    raise ValueError(f"The preferred My Subtitle file is missing: {fixed}")
        except (OSError, ValueError) as exc:
            self._append_log(f"Could not load My Subtitle preference: {exc}\n")
            self.fixed_status_label.setText(f"Could not load My Subtitle preference: {exc}")
            return
        if generated != self.current_generated:
            old_fixed = generated.with_name(f"{generated.stem}_fixed{generated.suffix}")
            try:
                if old_fixed.is_file() and not fixed.exists():
                    old_fixed.rename(fixed)
                elif old_fixed.is_file() and fixed.exists():
                    self._append_log(f"Both subtitle versions exist; using {fixed} and keeping {old_fixed}.\n")
            except OSError as exc:
                self._append_log(f"Could not rename the previous subtitle: {exc}\n")
                self.fixed_status_label.setText("Could not rename previous subtitle; see the log.")
                return
            self.current_generated = generated
            self.current_fixed = fixed
            self.saved_fixed_path = None
            self.generated_fingerprint = None
            self.last_fixed_hash = None
            self.external_hash = None
            self.prompted_external_hash = None
            self.fixed_external_conflict = False
            self.editor_loaded = False
            self.fixed_document = None
            self.fixed_dirty = False
            self.style_fixed_button.setEnabled(False)
            self.video_widget.set_subtitle_style(None)
            self.deleted_cues = {}
            self._set_entries(self.generated_grid, [])
            self._set_entries(self.fixed_grid, [])
            self._refresh_selected_caption_views()
        self.generated_path_label.setText(str(generated))
        self.fixed_path_label.setText(str(fixed))
        self.generated_path_label.setToolTip(str(generated))
        self.fixed_path_label.setToolTip(str(fixed))
        if not generated.is_file():
            self.fixed_status_label.setText("Waiting for OCR output…")
            self.save_fixed_button.setEnabled(False)
            self.reload_fixed_button.setEnabled(False)
            return
        if self.fixed_grid.state() == QAbstractItemView.EditingState:
            return
        try:
            stat = generated.stat()
        except OSError as exc:
            self._append_log(f"Could not inspect generated subtitle: {exc}")
            self.fixed_status_label.setText("Could not inspect subtitle; see the log.")
            return
        fingerprint = (stat.st_size, stat.st_mtime_ns)
        if not self.editor_loaded or fingerprint != self.generated_fingerprint:
            try:
                generated_doc = read_document(generated)
                unmatched_deletions = []
                if not self.editor_loaded:
                    self.current_fixed = fixed
                    fixed_hash = file_hash(fixed) if fixed.is_file() else None
                    self.saved_fixed_path = fixed if fixed_hash is not None else None
                    saved_deletions = (
                        load_deleted_cues(self._base(), generated) if fixed_hash else {}
                    )
                    fixed_doc = read_document(fixed if fixed_hash else generated)
                    if fixed_hash and file_hash(fixed) != fixed_hash:
                        raise OSError("My Subtitle changed while loading; retry.")
                    empty_fixed = fixed_hash is not None and not fixed_doc["_text"].strip()
                    if empty_fixed:
                        fixed_doc = generated_doc
                    self.fixed_document = fixed_doc
                    self.style_fixed_button.setEnabled(fixed_doc["format"] == "ass")
                    self._update_subtitle_style_preview()
                    self.last_fixed_hash = fixed_hash
                    fixed_entries: list[dict] = [
                        dict(entry, _source_index=index)
                        for index, entry in enumerate(
                            [] if empty_fixed else fixed_doc["entries"]
                        )
                    ]
                    if fixed_hash is None:
                        for entry in fixed_entries:
                            entry["text"] = fix_rtl_unicode_controls(entry["text"])
                    deleted_cues = {}
                    fixed_entries = align_fixed_entries(
                        generated_doc["entries"], fixed_entries, allow_missing=True, populate_rtl=True
                    )
                    if fixed_hash:
                        for index, entry in enumerate(fixed_entries[:len(generated_doc["entries"])], start=1):
                            if entry.get("_source_index") is None:
                                generated_entry = generated_doc["entries"][index - 1]
                                deleted_cues[index] = saved_deletions.get(index, {
                                    "start": generated_entry["start"],
                                    "end": generated_entry["end"],
                                    "fixed_start": generated_entry["start"],
                                    "fixed_end": generated_entry["end"],
                                })
                                entry["_deleted"] = True
                                entry["text"] = "[Deleted]"
                else:
                    deleted_cues = {}
                    for cue in self.deleted_cues.values():
                        start = timestamp_to_seconds(cue["start"])
                        matches = [
                            index for index, entry in enumerate(generated_doc["entries"], start=1)
                            if abs(timestamp_to_seconds(entry["start"]) - start) < 0.001
                        ]
                        if len(matches) > 1:
                            end = timestamp_to_seconds(cue["end"])
                            exact_matches = [
                                index for index in matches
                                if abs(timestamp_to_seconds(generated_doc["entries"][index - 1]["end"]) - end) < 0.001
                            ]
                            if len(exact_matches) == 1:
                                matches = exact_matches
                        if len(matches) > 1 or (matches and matches[0] in deleted_cues):
                            raise ValueError("Cannot safely align a deleted cue with the updated OCR output.")
                        if matches:
                            deleted_cues[matches[0]] = cue
                        else:
                            unmatched_deletions.append(cue)
                    fixed_entries = self._fixed_entries()
                    fixed_entries = align_fixed_entries(
                        generated_doc["entries"],
                        fixed_entries,
                        deleted_cues=deleted_cues,
                        allow_missing=True,
                        populate_rtl=True,
                    )
                for cue in unmatched_deletions:
                    fixed_entries.append({
                        "start": cue.get("fixed_start") or cue["start"],
                        "end": cue.get("fixed_end") or cue["end"],
                        "text": "[Deleted]",
                        "_deleted": True,
                        "_source_index": cue.get("_source_index"),
                        "_settings": cue.get("_settings", ""),
                    })
                    deleted_cues[len(fixed_entries)] = cue
                self.generated_fingerprint = fingerprint
                self.editor_loaded = True
                self.deleted_cues = deleted_cues
                selection_state = [
                    (table.currentRow(), table.currentColumn(),
                     [index.row() for index in table.selectionModel().selectedRows()])
                    for table in (self.generated_grid, self.fixed_grid)
                ]
                self._set_entries(self.generated_grid, generated_doc["entries"])
                self._set_entries(self.fixed_grid, fixed_entries)
                for table, (current_row, current_column, selected_rows) in zip(
                    (self.generated_grid, self.fixed_grid), selection_state
                ):
                    blocked = table.blockSignals(True)
                    selection = table.selectionModel()
                    selection.clearSelection()
                    if 0 <= current_row < table.rowCount():
                        selection.setCurrentIndex(
                            table.model().index(current_row, max(0, current_column)),
                            QItemSelectionModel.NoUpdate,
                        )
                    for row in selected_rows:
                        if row < table.rowCount():
                            selection.select(
                                table.model().index(row, 0),
                                QItemSelectionModel.Select | QItemSelectionModel.Rows,
                            )
                    table.blockSignals(blocked)
                    self._caption_selection_changed(table)
                self._refresh_fixed_playback_entries()
                self._align_editor_rows()
                self._refresh_selected_caption_views()
                self.fixed_status_label.setText(
                    "Unsaved changes." if self.fixed_dirty else "Staged; click Save to write the file."
                )
                self.save_fixed_button.setEnabled(True)
                self.reload_fixed_button.setEnabled(True)
            except (OSError, ValueError, UnicodeError) as exc:
                self._append_log(f"Subtitle editor: {exc}")
                self.fixed_status_label.setText("Could not refresh subtitle; see the log.")
            return
        if self.editor_loaded:
            try:
                disk_hash = file_hash(fixed) if fixed.is_file() else None
            except OSError as exc:
                self._append_log(f"Could not check My Subtitle file: {exc}")
                return
            if disk_hash != self.last_fixed_hash:
                self.fixed_external_conflict = True
                self.external_hash = disk_hash
                message = (
                    "External changes not loaded. Use Reload to review them."
                    if self.prompted_external_hash == disk_hash
                    else "External My Subtitle changes detected; return to this window to reload."
                )
                self.fixed_status_label.setText(message)

    def _clear_editor(self, message: str) -> None:
        self._cancel_crop_capture()
        self.current_generated = None
        self.current_fixed = None
        self.saved_fixed_path = None
        self.deleted_cues = {}
        self.fixed_document = None
        self.fixed_dirty = False
        self.style_fixed_button.setEnabled(False)
        self.video_widget.set_subtitle_style(None)
        self.fixed_playback_entries = []
        self.video_widget.set_subtitle("")
        self.generated_fingerprint = None
        self.last_fixed_hash = None
        self.external_hash = None
        self.prompted_external_hash = None
        self.fixed_external_conflict = False
        self.editor_loaded = False
        self.generated_path_label.setText(message)
        self.fixed_path_label.setText("")
        self.fixed_status_label.setText("Select a video to view My Subtitle.")
        self.copy_status_label.setText("Select a cue to copy it to My Subtitle.")
        self.copy_generated_button.setEnabled(False)
        self.delete_fixed_button.setEnabled(False)
        self._set_entries(self.generated_grid, [])
        self._set_entries(self.fixed_grid, [])
        self.save_fixed_button.setEnabled(False)
        self.reload_fixed_button.setEnabled(False)
        self._refresh_selected_caption_views()

    def _set_entries(self, table: QTableWidget, entries: list[dict]) -> None:
        self.updating_grids = True
        table.blockSignals(True)
        table.setRowCount(len(entries))
        selected_rows = {index.row() for index in table.selectionModel().selectedRows()}
        for row, entry in enumerate(entries):
            start, end = str(entry["start"]), str(entry["end"])
            if table is self.fixed_grid and self.fixed_document and self.fixed_document["format"] == "ass":
                start = timestamp_to_ass(start) if "," in start else start
                end = timestamp_to_ass(end) if "," in end else end
            values = [str(row + 1), start, end, str(entry["text"])]
            for col, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if col == 3 and OCR_REVIEW_MARKER in value:
                    cell.setForeground(QBrush(QColor("#df5353")))
                if col == 0:
                    cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    if table is self.fixed_grid:
                        cell.setText(f"{'✕' if entry.get('_deleted') else '✓'} {row + 1}")
                        cell.setForeground(QBrush(QColor("#df5353" if entry.get("_deleted") else "#35a85b")))
                        cell.setToolTip("Click to exclude or include this cue when saving.")
                        cell.setData(Qt.UserRole, entry.get("_source_index"))
                        cell.setData(Qt.UserRole + 1, entry.get("_settings"))
                table.setItem(row, col, cell)
            checkbox = QCheckBox()
            # Focusing a cell widget makes the table replace its multi-selection.
            checkbox.setFocusPolicy(Qt.NoFocus)
            checkbox.setToolTip(f"Select caption {row + 1}")
            checkbox.setAccessibleName(f"Select caption {row + 1}")
            checkbox.setChecked(row in selected_rows)
            checkbox.toggled.connect(
                lambda checked, grid=table, selected_row=row: self._caption_checkbox_toggled(grid, selected_row, checked)
            )
            table.setCellWidget(row, 4, checkbox)
            if table is self.fixed_grid and entry.get("_deleted"):
                self._mark_fixed_row_deleted(row)
        table.blockSignals(False)
        self.updating_grids = False
        if table is self.generated_grid:
            self.copy_generated_button.setEnabled(False)

    def _caption_checkbox_toggled(self, table: QTableWidget, row: int, checked: bool) -> None:
        selection = table.selectionModel()
        index = table.model().index(row, 0)
        if checked:
            selection.setCurrentIndex(index, QItemSelectionModel.NoUpdate)
        selection.select(
            index,
            (QItemSelectionModel.Select if checked else QItemSelectionModel.Deselect)
            | QItemSelectionModel.Rows,
        )

    def _selectable_bad_caption_rows(self) -> list[int]:
        rows = []
        for row in range(self.generated_grid.rowCount()):
            if row + 1 in self.deleted_cues:
                continue
            gen_start = self.generated_grid.item(row, 1)
            gen_end = self.generated_grid.item(row, 2)
            gen_text = self.generated_grid.item(row, 3)
            my_start = self.fixed_grid.item(row, 1)
            my_end = self.fixed_grid.item(row, 2)
            my_text = self.fixed_grid.item(row, 3)
            if (
                gen_start is None or gen_end is None or gen_text is None
                or my_start is None or my_end is None or my_text is None
            ):
                continue
            generated_start, generated_end, generated_text = gen_start.text(), gen_end.text(), gen_text.text()
            fixed_start, fixed_end, fixed_text = my_start.text(), my_end.text(), my_text.text()
            if OCR_REVIEW_MARKER not in generated_text:
                continue
            if self.fixed_document and self.fixed_document["format"] == "ass":
                if "," in generated_start:
                    generated_start = timestamp_to_ass(generated_start)
                if "," in generated_end:
                    generated_end = timestamp_to_ass(generated_end)
            if (
                generated_start == fixed_start and generated_end == fixed_end
                and strip_rtl_unicode_controls(generated_text) == strip_rtl_unicode_controls(fixed_text)
            ):
                rows.append(row)
        return rows

    def _update_bad_caption_button(self) -> None:
        self.select_bad_captions_button.setEnabled(
            self.current_generated is not None and bool(self._selectable_bad_caption_rows())
        )

    def select_bad_captions(self) -> None:
        table = self.generated_grid
        rows = self._selectable_bad_caption_rows()
        if not rows:
            return
        selection = table.selectionModel()
        selection.setCurrentIndex(table.model().index(rows[0], 0), QItemSelectionModel.NoUpdate)
        marked = QItemSelection()
        for row in rows:
            index = table.model().index(row, 0)
            marked.select(index, index)
        selection.select(marked, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)

    def _caption_selection_changed(self, table: QTableWidget) -> None:
        rows = {index.row() for index in table.selectionModel().selectedRows()}
        for row in range(table.rowCount()):
            checkbox = table.cellWidget(row, 4)
            if isinstance(checkbox, QCheckBox):
                blocked = checkbox.blockSignals(True)
                checkbox.setChecked(row in rows)
                checkbox.blockSignals(blocked)
        self._refresh_selected_caption_views()

    def _mark_fixed_row_deleted(self, row: int) -> None:
        was_updating = self.updating_grids
        self.updating_grids = True
        was_blocked = self.fixed_grid.blockSignals(True)
        try:
            for column in range(self.fixed_grid.columnCount()):
                item = self.fixed_grid.item(row, column)
                if item is None:
                    continue
                item.setForeground(QBrush(QColor("#858d97")))
                font = item.font()
                font.setStrikeOut(True)
                item.setFont(font)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            caption = self.fixed_grid.item(row, 3)
            if caption is not None:
                caption.setText("[Deleted]")
            marker = self.fixed_grid.item(row, 0)
            if marker is not None:
                marker.setText(f"✕ {row + 1}")
                marker.setForeground(QBrush(QColor("#df5353")))
        finally:
            self.fixed_grid.blockSignals(was_blocked)
            self.updating_grids = was_updating

    def _align_editor_rows(self) -> None:
        row_count = max(self.generated_grid.rowCount(), self.fixed_grid.rowCount())
        for row in range(row_count):
            heights = [
                table.sizeHintForRow(row)
                for table in (self.generated_grid, self.fixed_grid)
                if row < table.rowCount()
            ]
            height = max([30, *heights])
            for table in (self.generated_grid, self.fixed_grid):
                if row < table.rowCount():
                    table.setRowHeight(row, height)

    def _sync_subtitle_scrollbars(self) -> None:
        for areas in (self.subtitle_scroll_areas, (self.generated_grid, self.fixed_grid)):
            needed = any(area.horizontalScrollBar().maximum() > 0 for area in areas)
            policy = Qt.ScrollBarAlwaysOn if needed else Qt.ScrollBarAsNeeded
            for area in areas:
                if area.horizontalScrollBarPolicy() != policy:
                    area.setHorizontalScrollBarPolicy(policy)

    def _sync_editor_selection(self, target: QTableWidget, row: int) -> None:
        if row >= 0 and row < target.rowCount() and target.currentRow() != row:
            target.setCurrentCell(row, 0)
            target.selectRow(row)
        fixed_row = self.fixed_grid.currentRow()
        self.delete_fixed_button.setEnabled(
            0 <= fixed_row < self.fixed_grid.rowCount()
            and self.current_fixed is not None
        )
        self._refresh_selected_caption_views()

    def _refresh_selected_caption_views(self) -> None:
        selected_rows = self.fixed_grid.selectionModel().selectedRows()
        fixed_row = selected_rows[0].row() if len(selected_rows) == 1 else self.fixed_grid.currentRow()
        fixed_item = (
            self.fixed_grid.item(fixed_row, 3)
            if len(selected_rows) == 1 and 0 <= fixed_row < self.fixed_grid.rowCount()
            else None
        )
        self.fixed_caption_editor.blockSignals(True)
        self.fixed_caption_editor.setPlainText(
            fixed_item.text() if fixed_item is not None else ""
        )
        self._color_fixed_caption_editor()
        self.fixed_caption_editor.setEnabled(
            fixed_item is not None
            and self.current_fixed is not None
            and fixed_row + 1 not in self.deleted_cues
        )
        self.fixed_caption_label.setEnabled(self.fixed_caption_editor.isEnabled())
        self.delete_fixed_button.setEnabled(
            bool(selected_rows)
            and self.current_fixed is not None
        )
        self.rtl_button.setEnabled(
            self.current_fixed is not None
            and any(index.row() + 1 not in self.deleted_cues for index in selected_rows)
        )
        self.rtl_all_button.setEnabled(
            self.current_fixed is not None
            and any(row + 1 not in self.deleted_cues for row in range(self.fixed_grid.rowCount()))
        )
        self.fixed_caption_editor.blockSignals(False)

        generated_row = self.generated_grid.currentRow()
        selected_generated = self.generated_grid.selectionModel().selectedRows()
        self._update_bad_caption_button()
        self.copy_generated_button.setEnabled(
            self.current_fixed is not None and bool(selected_generated)
        )
        self.process_caption_button.setEnabled(
            self.batch_process is None and self.aux_process is None
            and self.current_generated is not None and self.current_generated.is_file()
            and bool(selected_generated)
        )
        if (
            generated_row < 0
            or generated_row != fixed_row
            or generated_row >= self.generated_grid.rowCount()
            or self.current_generated is None
        ):
            self.generated_crop_preview.set_placeholder(
                "Select a generated caption to view its OCR crop."
            )
            return
        self._update_generated_crop_preview(generated_row)

    def _update_generated_crop_preview(self, row: int) -> None:
        self._cancel_crop_capture()
        if self.current_generated is None or row < 0:
            self.generated_crop_preview.set_placeholder(
                "Select a generated caption to view its OCR crop."
            )
            return
        try:
            crop_path = load_caption_crop(
                self._base(), self.current_generated, row + 1
            )
        except (OSError, ValueError) as exc:
            self._append_log(f"Could not load OCR crop metadata: {exc}")
            self.generated_crop_preview.set_placeholder(
                "Could not load OCR crop metadata."
            )
            return
        if crop_path is None:
            video = self._selected_video_path()
            if (
                video is not None
                and self._restore_preview_from_retained_frames(row, video)
            ):
                return
            crop_file = (
                self._project_folders()["crops"] / f"{video.stem}.txt"
                if video is not None
                else None
            )
            if video is None or not video.is_file() or crop_file is None or not crop_file.is_file():
                self.generated_crop_preview.set_placeholder(
                    "No PNG is available for this caption."
                )
                return
            self._start_crop_capture(row, video, crop_file)
        elif not self.generated_crop_preview.set_image(crop_path):
            self._append_log(f"Could not load OCR crop image: {crop_path}")
            self.generated_crop_preview.set_placeholder(
                "Could not load the saved OCR crop image."
            )

    def _restore_preview_from_retained_frames(self, row: int, video: Path) -> bool:
        if self.current_generated is None:
            return False
        frames_dir = self.current_generated.parent / f"_frames_tmp_{video.stem}"
        if not frames_dir.is_dir():
            return False
        start_item = self.generated_grid.item(row, 1)
        end_item = self.generated_grid.item(row, 2)
        text_item = self.generated_grid.item(row, 3)
        if start_item is None or end_item is None or text_item is None:
            return False
        try:
            start = timestamp_to_seconds(start_item.text())
            end = timestamp_to_seconds(end_item.text())
            target_frame = round(((start + end) / 2) * self.fps.value()) + 1
            available_frames = []
            for frame_path in frames_dir.glob("f_*.png"):
                match = re.fullmatch(r"f_(\d+)", frame_path.stem)
                if match:
                    available_frames.append((int(match.group(1)), frame_path))
            if not available_frames:
                return False
            _frame_number, frame_path = min(
                available_frames,
                key=lambda frame: abs(frame[0] - target_frame),
            )
            write_caption_crop_mapping(
                self._base() / "metadata",
                self.current_generated,
                video,
                [(
                    start,
                    end,
                    text_item.text(),
                    str(frame_path),
                    row + 1,
                )],
            )
            crop_path = load_caption_crop(
                self._base(), self.current_generated, row + 1
            )
            if crop_path is None or not self.generated_crop_preview.set_image(crop_path):
                raise OSError("The retained OCR frame could not be loaded.")
        except (OSError, ValueError) as exc:
            self._append_log(f"Could not restore retained OCR frame preview: {exc}")
            self.generated_crop_preview.set_placeholder(
                "Could not load the retained OCR frame."
            )
            return False
        return True

    def _start_crop_capture(
        self, row: int, video: Path, crop_file: Path
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.generated_crop_preview.set_placeholder(
                "FFmpeg is required to generate a crop preview."
            )
            self._append_log(
                "Could not generate OCR crop preview: ffmpeg was not found on PATH."
            )
            return
        temp_path = None
        try:
            crop_values = [
                int(value.strip())
                for value in crop_file.read_text(encoding="utf-8").strip().split(",")
            ]
            if len(crop_values) != 4:
                raise ValueError("Crop box must contain x,y,width,height.")
            x, y, width, height = crop_values
            if x < 0 or y < 0 or width <= 0 or height <= 0:
                raise ValueError("Crop box coordinates and dimensions are invalid.")
            start_item = self.generated_grid.item(row, 1)
            end_item = self.generated_grid.item(row, 2)
            text_item = self.generated_grid.item(row, 3)
            if start_item is None or end_item is None or text_item is None:
                raise ValueError("Could not read the selected generated subtitle cue.")
            start_seconds = timestamp_to_seconds(start_item.text())
            end_seconds = timestamp_to_seconds(end_item.text())
            midpoint = max(0.0, (start_seconds + end_seconds) / 2)
            fd, temp_name = tempfile.mkstemp(
                prefix="zimbo-caption-crop-", suffix=".png"
            )
            os.close(fd)
            temp_path = Path(temp_name)
            request = {
                "row": row,
                "video": video,
                "subtitle": self.current_generated,
                "start": start_seconds,
                "end": end_seconds,
                "text": text_item.text(),
                "temp": temp_path,
            }
            process = QProcess(self)
            process.setProgram(ffmpeg)
            process.setArguments(
                [
                    "-y",
                    "-ss",
                    str(midpoint),
                    "-i",
                    str(video),
                    "-vf",
                    f"crop={width}:{height}:{x}:{y}",
                    "-frames:v",
                    "1",
                    str(temp_path),
                ]
            )
            process.finished.connect(
                lambda code, _status, proc=process, req=request:
                    self._finish_crop_capture(proc, req, code)
            )
            process.errorOccurred.connect(
                lambda error, proc=process, req=request:
                    self._crop_capture_error(proc, req, error)
            )
            self.crop_request = request
            self.crop_process = process
            self.generated_crop_preview.set_placeholder(
                "Generating OCR crop preview…"
            )
            process.start()
        except (OSError, ValueError) as exc:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            self.generated_crop_preview.set_placeholder(
                "Could not generate the OCR crop preview."
            )
            self._append_log(f"Could not start OCR crop preview: {exc}")

    def _crop_capture_error(
        self, process: QProcess, request: dict, error: QProcess.ProcessError
    ) -> None:
        if process != self.crop_process or request is not self.crop_request:
            return
        if error == QProcess.FailedToStart:
            self._append_log(
                f"Could not start FFmpeg for OCR crop preview: {process.errorString()}"
            )
            self._finish_crop_capture(process, request, -1)

    def _finish_crop_capture(
        self, process: QProcess, request: dict, exit_code: int
    ) -> None:
        if process != self.crop_process or request is not self.crop_request:
            return
        self.crop_process = None
        self.crop_request = None
        process.deleteLater()
        temp_path = request["temp"]
        if exit_code != 0 or not temp_path.is_file() or temp_path.stat().st_size == 0:
            error_text = bytes(process.readAllStandardError()).decode(
                "utf-8", errors="replace"
            ).strip()
            if error_text:
                self._append_log(f"FFmpeg crop extraction failed: {error_text}")
            self.generated_crop_preview.set_placeholder(
                "Could not extract this OCR crop from the video."
            )
            temp_path.unlink(missing_ok=True)
            return
        if (
            self.current_generated != request["subtitle"]
            or self._selected_video_path() != request["video"]
            or self.generated_grid.currentRow() != request["row"]
        ):
            temp_path.unlink(missing_ok=True)
            return
        try:
            write_caption_crop_mapping(
                self._base() / "metadata",
                request["subtitle"],
                request["video"],
                [(
                    request["start"],
                    request["end"],
                    request["text"],
                    str(temp_path),
                    request["row"] + 1,
                )],
            )
            crop_path = load_caption_crop(
                self._base(), request["subtitle"], request["row"] + 1
            )
            if crop_path is None or not self.generated_crop_preview.set_image(crop_path):
                raise OSError("The extracted OCR crop could not be loaded.")
        except (OSError, ValueError) as exc:
            self.generated_crop_preview.set_placeholder(
                "Could not save or display the extracted OCR crop."
            )
            self._append_log(f"Could not save OCR crop preview: {exc}")
        finally:
            temp_path.unlink(missing_ok=True)

    def _cancel_crop_capture(self) -> None:
        process = self.crop_process
        request = self.crop_request
        self.crop_process = None
        self.crop_request = None
        if process is not None:
            if process.state() != QProcess.NotRunning:
                process.kill()
                process.waitForFinished(1000)
            process.deleteLater()
        if request is not None:
            request["temp"].unlink(missing_ok=True)

    def on_fixed_caption_text_changed(self) -> None:
        if self.updating_grids:
            return
        self._color_fixed_caption_editor()
        selected = self.fixed_grid.selectionModel().selectedRows()
        if len(selected) != 1:
            return
        row = selected[0].row()
        item = self.fixed_grid.item(row, 3) if row >= 0 else None
        if item is not None and item.text() != self.fixed_caption_editor.toPlainText():
            self.updating_grids = True
            item.setText(self.fixed_caption_editor.toPlainText())
            self.updating_grids = False
            self._color_caption_item(self.fixed_grid, row)
            self._mark_fixed_dirty()
            self._align_editor_rows()
            self._refresh_fixed_playback_entries()
            self._update_bad_caption_button()

    def copy_generated_to_fixed(self) -> None:
        rows = sorted(index.row() for index in self.generated_grid.selectionModel().selectedRows())
        if not rows:
            self.copy_status_label.setText("Select generated captions to copy.")
            return
        updates = []
        for row in rows:
            if row >= self.fixed_grid.rowCount():
                self.copy_status_label.setText(
                    f"Cannot copy caption {row + 1}: the matching My Subtitle row is unavailable; reload."
                )
                return
            source_start = self.generated_grid.item(row, 1)
            source_end = self.generated_grid.item(row, 2)
            source_text = self.generated_grid.item(row, 3)
            target_start = self.fixed_grid.item(row, 1)
            target_end = self.fixed_grid.item(row, 2)
            target_text = self.fixed_grid.item(row, 3)
            if (
                source_start is None or source_end is None or source_text is None
                or target_start is None or target_end is None or target_text is None
                or (row + 1 in self.deleted_cues and self.fixed_grid.item(row, 0) is None)
            ):
                self.copy_status_label.setText(f"Could not copy caption {row + 1}; reload the subtitle.")
                return
            text = fix_rtl_unicode_controls(source_text.text())
            start, end = source_start.text(), source_end.text()
            if self.fixed_document and self.fixed_document["format"] == "ass":
                start = timestamp_to_ass(start) if "," in start else start
                end = timestamp_to_ass(end) if "," in end else end
            entry = {"start": start, "end": end, "text": text}
            updates.append((row, entry, (target_start, target_end, target_text)))
        was_updating = self.updating_grids
        was_blocked = self.fixed_grid.blockSignals(True)
        self.updating_grids = True
        try:
            for row, entry, target_items in updates:
                if row + 1 in self.deleted_cues:
                    self.restore_deleted_fixed_cue(row, entry, refresh=False)
                else:
                    for item, key in zip(target_items, ("start", "end", "text")):
                        item.setText(entry[key])
                self._color_caption_item(self.fixed_grid, row)
        finally:
            self.fixed_grid.blockSignals(was_blocked)
            self.updating_grids = was_updating
        self._mark_fixed_dirty()
        self._align_editor_rows()
        self._refresh_fixed_playback_entries()
        self._refresh_selected_caption_views()
        self.copy_status_label.setText(f"Copied {len(updates)} caption(s) to staged My Subtitle.")

    def restore_deleted_fixed_cue(self, row: int, entry: dict, *, refresh: bool = True) -> None:
        if row + 1 not in self.deleted_cues:
            return
        self.deleted_cues.pop(row + 1)
        was_updating = self.updating_grids
        was_blocked = self.fixed_grid.blockSignals(True)
        self.updating_grids = True
        try:
            for column in range(self.fixed_grid.columnCount()):
                item = self.fixed_grid.item(row, column)
                if item is None:
                    continue
                font = item.font()
                font.setStrikeOut(False)
                item.setFont(font)
                item.setForeground(QBrush(self.fixed_grid.palette().color(QPalette.ColorRole.Text)))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | (Qt.ItemIsEditable if column else Qt.NoItemFlags))
            marker = self.fixed_grid.item(row, 0)
            marker.setText(f"✓ {row + 1}")
            marker.setForeground(QBrush(QColor("#35a85b")))
            for column, key in ((1, "start"), (2, "end"), (3, "text")):
                self.fixed_grid.item(row, column).setText(entry[key])
            self._color_caption_item(self.fixed_grid, row)
        finally:
            self.fixed_grid.blockSignals(was_blocked)
            self.updating_grids = was_updating
        if refresh:
            self._mark_fixed_dirty()
            self._refresh_fixed_playback_entries()
            self._refresh_selected_caption_views()
            self.copy_status_label.setText("Restored cue in the staged subtitle.")

    def delete_fixed_cue(self) -> None:
        for index in self.fixed_grid.selectionModel().selectedRows():
            self._toggle_fixed_cue(index.row())

    def fix_selected_rtl(self) -> None:
        rows = [index.row() for index in self.fixed_grid.selectionModel().selectedRows()
                if index.row() + 1 not in self.deleted_cues]
        self._fix_rtl_rows(rows)

    def fix_all_rtl(self) -> None:
        self._fix_rtl_rows([
            row for row in range(self.fixed_grid.rowCount()) if row + 1 not in self.deleted_cues
        ])

    def _fix_rtl_rows(self, rows: list[int]) -> None:
        changed = False
        was_updating = self.updating_grids
        self.updating_grids = True
        try:
            for row in rows:
                item = self.fixed_grid.item(row, 3)
                if item is not None:
                    fixed = fix_rtl_unicode_controls(item.text())
                    if fixed != item.text():
                        item.setText(fixed)
                        changed = True
        finally:
            self.updating_grids = was_updating
        if changed:
            self._mark_fixed_dirty()
            self._align_editor_rows()
            self._refresh_fixed_playback_entries()
            self._refresh_selected_caption_views()

    def _fixed_cell_clicked(self, row: int, column: int) -> None:
        if column == 0:
            self._toggle_fixed_cue(row)

    def _toggle_fixed_cue(self, row: int) -> None:
        if row < 0 or row >= self.fixed_grid.rowCount():
            return
        if row + 1 in self.deleted_cues:
            saved = self.deleted_cues[row + 1]
            source = self.generated_grid if row < self.generated_grid.rowCount() else self.fixed_grid
            text = saved.get("_text")
            if text is None:
                text = source.item(row, 3).text()
                if source is self.generated_grid:
                    text = fix_rtl_unicode_controls(text)
            entry = {
                "start": saved.get("fixed_start") or source.item(row, 1).text(),
                "end": saved.get("fixed_end") or source.item(row, 2).text(),
                "text": text,
            }
            if self.fixed_document and self.fixed_document["format"] == "ass":
                for key in ("start", "end"):
                    if "," in entry[key]:
                        entry[key] = timestamp_to_ass(entry[key])
            self.restore_deleted_fixed_cue(row, entry)
            return
        marker = self.fixed_grid.item(row, 0)
        source = self.generated_grid if row < self.generated_grid.rowCount() else self.fixed_grid
        self.deleted_cues[row + 1] = {
            "start": source.item(row, 1).text(),
            "end": source.item(row, 2).text(),
            "fixed_start": self.fixed_grid.item(row, 1).text(),
            "fixed_end": self.fixed_grid.item(row, 2).text(),
            "_text": self.fixed_grid.item(row, 3).text(),
            "_source_index": marker.data(Qt.UserRole),
            "_settings": marker.data(Qt.UserRole + 1),
        }
        self._mark_fixed_row_deleted(row)
        self._mark_fixed_dirty()
        self._refresh_fixed_playback_entries()
        self._refresh_selected_caption_views()

    def _fixed_entries(self) -> list[dict]:
        result = []
        for row in range(self.fixed_grid.rowCount()):
            if row + 1 in self.deleted_cues:
                continue
            result.append(
                {
                    "start": self.fixed_grid.item(row, 1).text(),
                    "end": self.fixed_grid.item(row, 2).text(),
                    "text": self.fixed_grid.item(row, 3).text(),
                    "_source_index": self.fixed_grid.item(row, 0).data(Qt.UserRole),
                    "_settings": self.fixed_grid.item(row, 0).data(Qt.UserRole + 1)
                    or "",
                }
            )
        return result

    def _reindex_fixed_source_rows(self) -> None:
        source_index = 0
        was_updating = self.updating_grids
        self.updating_grids = True
        was_blocked = self.fixed_grid.blockSignals(True)
        try:
            for row in range(self.fixed_grid.rowCount()):
                index_item = self.fixed_grid.item(row, 0)
                if index_item is None:
                    continue
                if row + 1 in self.deleted_cues:
                    index_item.setData(Qt.UserRole, None)
                    self.deleted_cues[row + 1]["_source_index"] = None
                else:
                    index_item.setData(Qt.UserRole, source_index)
                    source_index += 1
        finally:
            self.fixed_grid.blockSignals(was_blocked)
            self.updating_grids = was_updating

    def on_fixed_cell_changed(self, _row: int, _column: int) -> None:
        if not self.updating_grids:
            if _column == 3:
                self._color_caption_item(self.fixed_grid, _row)
            self._mark_fixed_dirty()
            self._align_editor_rows()
            self._refresh_selected_caption_views()
            self._refresh_fixed_playback_entries()

    def _color_caption_item(self, table: QTableWidget, row: int) -> None:
        item = table.item(row, 3)
        if item is None:
            return
        color = QColor("#df5353") if OCR_REVIEW_MARKER in item.text() else table.palette().color(QPalette.ColorRole.Text)
        blocked = table.blockSignals(True)
        item.setForeground(QBrush(color))
        table.blockSignals(blocked)

    def _color_fixed_caption_editor(self) -> None:
        self.fixed_caption_editor.setStyleSheet(
            "color: #df5353;" if OCR_REVIEW_MARKER in self.fixed_caption_editor.toPlainText() else ""
        )

    def _mark_fixed_dirty(self) -> None:
        self.fixed_dirty = True
        self.fixed_status_label.setText("Unsaved changes.")

    def _update_subtitle_style_preview(self) -> None:
        if self.fixed_document is None or self.fixed_document["format"] != "ass":
            self.video_widget.set_subtitle_style(None)
            return
        try:
            style = read_ass_style(self.fixed_document)
            resolution = []
            for axis, default in (("X", 384), ("Y", 288)):
                match = re.search(rf"(?im)^\s*PlayRes{axis}\s*:\s*(\d+)\s*$", self.fixed_document["_text"])
                value = int(match.group(1)) if match else default
                if value <= 0:
                    raise ValueError(f"Invalid ASS PlayRes{axis}.")
                resolution.append(value)
            self.video_widget.set_subtitle_style(style, (resolution[0], resolution[1]))
        except ValueError as exc:
            self.video_widget.set_subtitle_style(None)
            self._append_log(f"Could not preview ASS style: {exc}")

    def edit_subtitle_style(self) -> None:
        if self.fixed_document is None:
            return
        try:
            style = read_ass_style(self.fixed_document)
        except ValueError as exc:
            QMessageBox.warning(self, "My Subtitle Style", str(exc))
            return
        dialog = SubtitleStyleDialog(style, self)
        while dialog.exec() == QDialog.Accepted:
            try:
                updated = update_ass_style(self.fixed_document, dialog.style_values())
            except ValueError as exc:
                QMessageBox.warning(self, "My Subtitle Style", str(exc))
                continue
            if updated["_text"] != self.fixed_document["_text"]:
                self.fixed_document = updated
                self._mark_fixed_dirty()
                self._update_subtitle_style_preview()
            return

    def _confirm_unsaved_changes(self) -> bool:
        if not self.fixed_dirty:
            return True
        choice = QMessageBox.question(
            self, "Unsaved My Subtitle changes",
            "Save your staged My Subtitle changes before continuing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if choice == QMessageBox.Save:
            return self.save_fixed(show_errors=True)
        if choice == QMessageBox.Discard:
            return True
        return False

    def import_my_subtitle(self) -> None:
        if self.current_generated is None or self.current_fixed is None or not self.editor_loaded:
            QMessageBox.information(self, "Import My Subtitle", "Select a video with a generated subtitle first.")
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "Import My Subtitle", str(self.current_fixed.parent),
            "Subtitle files (*.ass *.srt);;ASS subtitles (*.ass);;SRT subtitles (*.srt)",
        )
        if not selected:
            return
        try:
            document = read_document(Path(selected))
            validate_document(document)
            if document["format"] == "srt":
                choice = QMessageBox.question(
                    self, "Convert SRT to ASS",
                    "The imported SRT will be converted to ASS. Timing is rounded to centiseconds "
                    "and some SRT formatting may not be retained. Continue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if choice != QMessageBox.Yes:
                    return
                document = srt_to_ass_document(document)
            generated_doc = read_document(self.current_generated)
            imported = [dict(entry, _source_index=index) for index, entry in enumerate(document["entries"])]
            aligned = align_fixed_entries(generated_doc["entries"], imported, allow_missing=True)
            deleted = {}
            for index, entry in enumerate(aligned[:len(generated_doc["entries"])], start=1):
                if entry.get("_source_index") is None:
                    original = generated_doc["entries"][index - 1]
                    deleted[index] = {
                        "start": original["start"], "end": original["end"],
                        "fixed_start": timestamp_to_ass(original["start"]),
                        "fixed_end": timestamp_to_ass(original["end"]),
                    }
                    entry["_deleted"] = True
                    entry["text"] = "[Deleted]"
            if not self._confirm_unsaved_changes():
                return
            target = self.current_generated.with_name(f"{self.current_generated.stem}_my.ass")
            if target != self.current_fixed and target.is_file():
                choice = QMessageBox.warning(
                    self, "Existing ASS subtitle",
                    f"Saving the import will replace the existing file:\n{target}\n\nContinue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if choice != QMessageBox.Yes:
                    return
            target_hash = (
                self.last_fixed_hash if target == self.current_fixed
                else file_hash(target) if target.is_file() else None
            )
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.critical(self, "Import My Subtitle", str(exc))
            return
        self.current_fixed = target
        self.last_fixed_hash = target_hash
        self.fixed_document = document
        self.deleted_cues = deleted
        self.fixed_external_conflict = False
        self.external_hash = None
        self.prompted_external_hash = None
        self.fixed_path_label.setText(str(target))
        self.fixed_path_label.setToolTip(str(target))
        self.style_fixed_button.setEnabled(True)
        self._set_entries(self.fixed_grid, aligned)
        self._mark_fixed_dirty()
        self._update_subtitle_style_preview()
        self._refresh_fixed_playback_entries()
        self._align_editor_rows()
        self._refresh_selected_caption_views()

    def export_my_subtitle(self) -> None:
        source = self.saved_fixed_path
        if source is None or not source.is_file():
            QMessageBox.information(self, "Export My Subtitle", "There is no saved My Subtitle to export.")
            return
        suffix = source.suffix.lower()
        selected, _ = QFileDialog.getSaveFileName(
            self, "Export My Subtitle", str(source),
            f"{suffix[1:].upper()} subtitles (*{suffix})",
        )
        if not selected:
            return
        destination = Path(selected)
        if not destination.suffix:
            destination = destination.with_suffix(suffix)
        if destination.suffix.lower() != suffix:
            QMessageBox.warning(self, "Export My Subtitle", f"Export must use the {suffix} format.")
            return
        temporary = None
        try:
            if destination.resolve() in {
                path.resolve() for path in (source, self.current_fixed, self.current_generated) if path is not None
            }:
                raise ValueError("Choose a different file for the export.")
            source_hash = file_hash(source)
            fd, temp_name = tempfile.mkstemp(prefix=".zimbo-export-", dir=str(destination.parent))
            temporary = Path(temp_name)
            os.close(fd)
            shutil.copyfile(source, temporary)
            if file_hash(source) != source_hash or file_hash(temporary) != source_hash:
                raise ValueError("My Subtitle changed during export; retry.")
            os.replace(temporary, destination)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export My Subtitle", str(exc))
            return
        finally:
            if temporary is not None and temporary.exists():
                try:
                    temporary.unlink()
                except OSError as exc:
                    QMessageBox.warning(self, "Export My Subtitle", f"Could not remove temporary file {temporary}:\n{exc}")
        self.fixed_status_label.setText(f"Exported saved My Subtitle to {destination}")

    def save_fixed(self, show_errors: bool) -> bool:
        if self.current_fixed is None or self.fixed_document is None:
            if show_errors:
                QMessageBox.information(self, "Save My Subtitle", "There is no staged subtitle to save yet.")
            return False
        try:
            current_hash = file_hash(self.current_fixed) if self.current_fixed.is_file() else None
            if current_hash != self.last_fixed_hash:
                choice = QMessageBox.warning(
                    self,
                    "External My Subtitle changes",
                    "The _my file changed outside this window. Saving replaces those disk changes. Continue?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if choice != QMessageBox.Yes:
                    self.fixed_external_conflict = True
                    return False
            self.fixed_document = write_staged_document(
                self.fixed_document,
                self.current_fixed,
                self._fixed_entries(),
                expected_sha256=current_hash,
            )
            self._reindex_fixed_source_rows()
            self._refresh_fixed_playback_entries()
            self.last_fixed_hash = file_hash(self.current_fixed)
            self.saved_fixed_path = self.current_fixed
            if self.current_generated is not None and self.current_generated.suffix.lower() != self.current_fixed.suffix.lower():
                try:
                    save_my_subtitle_format(self.current_generated)
                except (OSError, ValueError) as exc:
                    self.fixed_status_label.setText(f"File saved, but subtitle format preference failed: {exc}")
                    if show_errors:
                        QMessageBox.critical(self, "Save My Subtitle", self.fixed_status_label.text())
                    return False
            self.external_hash = None
            self.prompted_external_hash = None
            self.fixed_external_conflict = False
            self.fixed_dirty = False
            if self.current_generated is not None:
                try:
                    save_deleted_cues(self._base(), self.current_generated, self.deleted_cues)
                except (OSError, ValueError) as exc:
                    self.fixed_status_label.setText(f"File saved, but deletion metadata failed: {exc}")
                    self._append_log(f"Could not save deleted-cue metadata: {exc}")
                    if show_errors:
                        QMessageBox.critical(self, "Save My Subtitle", self.fixed_status_label.text())
                    return False
            self.fixed_status_label.setText("Saved.")
            return True
        except (OSError, ValueError, UnicodeError) as exc:
            self.fixed_status_label.setText(f"Save failed: {exc}")
            self._append_log(f"Could not save My Subtitle: {exc}")
            if show_errors:
                QMessageBox.critical(self, "Save My Subtitle", str(exc))
            return False

    def reload_fixed(self) -> None:
        if self.current_fixed is None or self.current_generated is None:
            return
        if not self._confirm_unsaved_changes():
            return
        self.editor_loaded = False
        self.fixed_dirty = False
        self.external_hash = None
        self.prompted_external_hash = None
        self.fixed_external_conflict = False
        self.update_editor()

    def check_external_change(self) -> None:
        if not self.current_fixed or not self.editor_loaded:
            return
        try:
            current_hash = file_hash(self.current_fixed) if self.current_fixed.is_file() else None
        except OSError as exc:
            self._append_log(f"Could not check My Subtitle file: {exc}")
            return
        if current_hash == self.last_fixed_hash:
            self.external_hash = None
            self.prompted_external_hash = None
            self.fixed_external_conflict = False
            return
        self.external_hash = current_hash
        self.fixed_external_conflict = True
        prompt_key = current_hash if current_hash is not None else "<missing>"
        if self.prompted_external_hash == prompt_key:
            return
        self.prompted_external_hash = prompt_key
        choice = QMessageBox.question(
            self,
            "External subtitle change",
            "My Subtitle changed outside Zimbo. Reload it now?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if choice == QMessageBox.Yes:
            self.reload_fixed()
        else:
            self.fixed_status_label.setText("External changes not loaded. Use Reload to review them.")

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.WindowStateChange
            and hasattr(self, "title_bar")
        ):
            self.title_bar.sync_window_state()
        if event.type() == QEvent.ActivationChange and self.isActiveWindow():
            self.check_external_change()

    def _ask_resume_existing(self, subtitle: Path) -> QMessageBox.StandardButton:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Subtitle already exists")
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setText(f"A subtitle already exists:\n{subtitle}\n\nResume from the last point?")
        dialog.setInformativeText("Choose No to start from the beginning in a new version.")
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.YesToAll
            | QMessageBox.StandardButton.Cancel
        )
        dialog.button(QMessageBox.StandardButton.YesToAll).setText("Always yes")
        dialog.setDefaultButton(QMessageBox.StandardButton.Yes)
        return QMessageBox.StandardButton(dialog.exec())

    def _plan_batch_outputs(self, videos: list[Path], fmt: str) -> list[str] | None:
        self.run_output_paths.clear()
        resume_names = []
        for video in videos:
            folder = self._output_folder(video.parent)
            existing = latest_versioned_file(folder, video.stem, fmt)
            resume = self.resume_existing.isChecked()
            new_version = self.new_version.isChecked()
            if existing and not resume and not new_version:
                choice = self._ask_resume_existing(existing)
                if choice == QMessageBox.StandardButton.YesToAll:
                    self.resume_existing.setChecked(True)
                    if not self._save_project_settings():
                        self.resume_existing.setChecked(False)
                        self.run_output_paths.clear()
                        return None
                    resume = True
                elif choice == QMessageBox.StandardButton.Yes:
                    resume = True
                elif choice == QMessageBox.StandardButton.No:
                    new_version = True
                else:
                    self.run_output_paths.clear()
                    return None
            if resume:
                resume_names.append(video.name)
            self.run_output_paths[video.name] = output_path_for_run(
                folder, video.stem, fmt, resume=resume, new_version=new_version
            )
        return resume_names

    def start_batch(self, mode: str = "batch") -> None:
        base = self._base()
        folders = self._project_folders()
        if not folders["videos"].is_dir():
            QMessageBox.warning(self, "Run OCR", f"Videos folder not found:\n{folders['videos']}")
            return
        targeted = mode in {"position", "caption"}
        selected_video = self._selected_video_path()
        videos = [selected_video] if targeted and selected_video is not None else (
            [] if targeted else self._checked_videos()
        )
        if not videos:
            QMessageBox.warning(
                self, "Run OCR", "Select a video first." if targeted else "Check at least one video first."
            )
            return
        if targeted and self.training_collect.isChecked():
            QMessageBox.warning(
                self, "Run OCR",
                "Turn off training-data collection before reprocessing a position or captions.",
            )
            return
        if self.training_collect.isChecked() and not self.training_dir.text().strip():
            QMessageBox.warning(self, "Run OCR", "Choose a training-data folder.")
            return
        if self.training_collect.isChecked() and not is_within_project(
            Path(self.training_dir.text().strip()), base
        ):
            QMessageBox.warning(
                self, "Run OCR",
                "Training data must be inside the selected project folder.",
            )
            return
        if self.training_collect.isChecked() and not self._save_project_settings():
            return
        if self.engine.currentData() == "surya":
            checkpoint = self.settings.get("SuryaCheckpoint", "")
            if checkpoint and not Path(checkpoint).is_dir():
                QMessageBox.warning(self, "Run OCR", f"Surya checkpoint folder not found:\n{checkpoint}")
                return
        if (self.engine.currentData() == "openai" or self.reocr_flagged.isChecked()) and not (
            self.settings.get("OpenAiApiKey") or os.environ.get("OPENAI_API_KEY")
        ):
            QMessageBox.warning(self, "Run OCR", "Configure an OpenAI API key in OCR settings first.")
            self.open_settings()
            return
        runtime_error = python_runtime_error(self.python)
        if runtime_error:
            QMessageBox.critical(
                self,
                "Python runtime not found",
                f"The EXE provides the GUI, but OCR requires Python 3.11 and the project's OCR packages.\n\n{runtime_error}",
            )
            return
        missing_tools = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
        if missing_tools:
            QMessageBox.critical(
                self,
                "FFmpeg tools not found",
                f"Add these tools to PATH before running OCR:\n{', '.join(missing_tools)}",
            )
            return

        fmt = self.output_format.currentText().lower()
        target = None
        expected_hash = None
        selected_cues = []
        player_position = None
        if targeted:
            target = self._selected_output_path(videos[0])
            if target is None and mode == "position":
                target = output_path_for_run(self._output_folder(videos[0].parent), videos[0].stem, fmt)
            if target is None or (mode == "caption" and not target.is_file()):
                QMessageBox.warning(self, "Run OCR", "Select a generated subtitle caption first.")
                return
            fmt = target.suffix.lower().lstrip(".")
            try:
                expected_hash = file_hash(target) if target.is_file() else "missing"
            except OSError as exc:
                QMessageBox.warning(self, "Run OCR", f"Could not inspect generated subtitle: {exc}")
                return
            if mode == "caption":
                selected_rows = sorted(index.row() for index in self.generated_grid.selectionModel().selectedRows())
                if not selected_rows:
                    QMessageBox.warning(self, "Run OCR", "Select a generated subtitle caption first.")
                    return
                try:
                    selected_cues = [
                        [row + 1, timestamp_to_seconds(self.generated_grid.item(row, 1).text()),
                         timestamp_to_seconds(self.generated_grid.item(row, 2).text())]
                        for row in selected_rows
                    ]
                except ValueError as exc:
                    QMessageBox.warning(self, "Run OCR", f"Invalid caption timing: {exc}")
                    return
            else:
                player_position = self.media_player.position() / 1000
                choice = QMessageBox.question(
                    self, "Run from current position",
                    f"Reprocess the selected video from {player_position:.2f} seconds? Generated captions from "
                    "that point onward will be saved as processing advances. Stopping keeps completed captions "
                    "and unprocessed captions. A caption already in progress will be reprocessed from its start. "
                    "My Subtitle will not be changed.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if choice != QMessageBox.Yes:
                    return
            self.run_output_paths = {videos[0].name: target}
            resume_names = []
        else:
            resume_names = self._plan_batch_outputs(videos, fmt)
            if resume_names is None:
                return
        discard_stage_for_run = False
        if (
            selected_video is not None
            and self.current_generated is not None
            and selected_video.name in self.run_output_paths
            and self.run_output_paths[selected_video.name] != self.current_generated
        ):
            if not self._confirm_unsaved_changes():
                self.run_output_paths.clear()
                return
            discard_stage_for_run = self.fixed_dirty

        args = [
            "-u",
            str(resource_path("run_batch.py")),
            "-VideosFolder",
            str(folders["videos"]),
            "-CropsFolder",
            str(folders["crops"]),
            "-LogsFolder",
            str(folders["logs"]),
            "-MetadataFolder",
            str(base / "metadata"),
            "-VideoNames",
            "|" + "|".join(video.name for video in videos) + "|",
            "-Engine",
            str(self.engine.currentData()),
            "-Language",
            str(self.language.currentData()),
            "-OutputFormat",
            fmt,
            "-ConsensusFrames",
            str(self.consensus.value()),
            "-Fps",
            str(self.fps.value()),
            "-PythonExe",
            self.python,
        ]
        if self.output_next_to.isChecked():
            args.append("-OutputNextToVideo")
        else:
            args.extend(["-OutputFolder", str(self._output_folder(videos[0].parent))])
        if self.engine.currentData() == "openai" or self.reocr_flagged.isChecked():
            args.extend(["-OpenAiModel", self.settings.get("OpenAiModel", "gpt-4o")])
        if self.reocr_flagged.isChecked():
            args.append("-ReocrFlagged")
        if self.limit_segments.value() > 0:
            args.extend(["-LimitSegments", str(self.limit_segments.value())])
        if self.engine.currentData() == "surya" and self.settings.get("SuryaInteractiveReview"):
            args.append("-InteractiveReview")
        args.append("-Overwrite")
        if targeted:
            args.extend(["-TargetSubtitle", str(target), "-ExpectedHash", expected_hash])
            if mode == "position":
                args.extend(["-StartAt", str(player_position)])
            elif len(selected_cues) > 1:
                args.extend(["-CueSelection", json.dumps(selected_cues)])
            else:
                cue_index, cue_start, cue_end = selected_cues[0]
                args.extend([
                    "-CueIndex", str(cue_index), "-CueStart", str(cue_start), "-CueEnd", str(cue_end),
                ])
        if resume_names:
            args.extend(["-ResumeVideoNames", "|" + "|".join(resume_names) + "|"])
        if self.llm_correct.isChecked():
            args.extend(["-LlmCorrect", "-LlmModel", self.llm_model.text().strip(), "-LlmHost", self.llm_host.text().strip()])
            if self.glossary.text().strip():
                args.extend(["-Glossary", self.glossary.text().strip()])
        if self.training_collect.isChecked():
            args.extend(["-TrainingDataDir", self.training_dir.text().strip()])

        self.log.clear()
        self.ocr_status_label.setText("Preparing OCR…")
        self.processing_crop_preview.set_placeholder("Waiting for OCR crop…")
        self.progress.setRange(0, max(1, len(videos)))
        self.progress.setValue(0)
        self.progress.set_action("Starting OCR…")
        self.current_video_label = ""
        self.current_stage_label = ""
        self.failed_batch_videos = []
        self.follow_batch_video = True
        self._progress_output = {False: "", True: ""}
        self._ollama_run = (
            (self.llm_host.text().strip(), self.llm_model.text().strip())
            if self.llm_correct.isChecked() else None
        )
        process = QProcess(self)
        process.setProgram(self.python)
        process.setArguments(args)
        process.setWorkingDirectory(str(resource_path(".")))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        try:
            environment.insert("MODEL_CACHE_DIR", str(model_cache_path()))
        except OSError as exc:
            QMessageBox.critical(self, "Model cache", f"Could not create the model cache folder:\n{exc}")
            self._set_running(False)
            return
        if self.settings.get("OpenAiApiKey"):
            environment.insert("OPENAI_API_KEY", self.settings["OpenAiApiKey"])
        checkpoint = self.settings.get("SuryaCheckpoint", "")
        if self.engine.currentData() == "surya":
            environment.insert("SURYA_OCR_CHECKPOINT", checkpoint)
        if self._ollama_run:
            try:
                self._ollama_marker_dir = tempfile.TemporaryDirectory(prefix="zimbo-ollama-")
            except OSError as exc:
                QMessageBox.critical(self, "Run OCR", f"Could not prepare AI model cleanup:\n{exc}")
                self._ollama_run = None
                self._set_running(False)
                return
            environment.insert("ZIMBO_OLLAMA_USAGE_MARKER", str(Path(self._ollama_marker_dir.name) / "used"))
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(lambda: self._read_process_output(process))
        process.readyReadStandardError.connect(lambda: self._read_process_output(process, True))
        process.finished.connect(self._batch_finished)
        process.errorOccurred.connect(self._process_error)
        self.batch_process = process
        if discard_stage_for_run:
            self.fixed_dirty = False
        self._set_running(True)
        process.start()
        self.update_editor()

    def _read_process_output(self, process: QProcess, stderr: bool = False) -> None:
        data = process.readAllStandardError() if stderr else process.readAllStandardOutput()
        text = bytes(data).decode("utf-8", errors="replace")
        if text:
            self._append_log(text)
            pending = self._progress_output[stderr] + text
            lines = pending.splitlines(keepends=True)
            self._progress_output[stderr] = ""
            if lines and not lines[-1].endswith(("\r", "\n")):
                self._progress_output[stderr] = lines.pop()
            self._parse_progress("".join(lines))
            self.update_editor()

    def _parse_progress(self, text: str) -> None:
        for line in text.splitlines():
            video_match = VIDEO_LINE.match(line)
            if video_match and not re.match(r"^[\d.]+%", video_match.group(3)):
                index, total, name = video_match.groups()
                self.current_video_label = f"[{index}/{total}] {name}"
                self.current_stage_label = ""
                self.progress.setRange(0, max(1, int(total)))
                self.progress.setValue(min(int(index), self.progress.maximum()))
                if self.follow_batch_video and not self.fixed_dirty:
                    self._select_video_by_name(name)
            if line.startswith("Extraction failed") and self.current_video_label not in self.failed_batch_videos:
                self.failed_batch_videos.append(self.current_video_label)
            llm = LLM_LINE.match(line)
            ocr = OCR_LINE.match(line)
            reocr = REOCR_LINE.match(line)
            if llm:
                self.current_stage_label = f"LLM correct {llm.group(1)}/{llm.group(2)}: {llm.group(3)}"
            elif ocr:
                self.ocr_status_label.setText(
                    f"Processing subtitle {ocr.group(1)} of {ocr.group(2)}"
                )
                self.current_stage_label = f"OCR {ocr.group(1)}/{ocr.group(2)}: {ocr.group(3)}"
            elif reocr:
                self.current_stage_label = f"GPT-4o re-OCR {reocr.group(1)}/{reocr.group(2)}: {reocr.group(3)}"
            elif line.startswith(("Extracting frames @", "Detecting subtitle segments", "Found ", "After merging", "Running local LLM")):
                self.current_stage_label = line.strip()
            if line.startswith("frames:"):
                frame_paths = [
                    Path(value.strip())
                    for value in line.removeprefix("frames:").split(", ")
                    if value.strip()
                ]
                frame_path = next((path for path in frame_paths if path.is_file()), None)
                if frame_path is not None and not self.processing_crop_preview.set_image(frame_path):
                    self.processing_crop_preview.set_placeholder(
                        "Could not display the OCR crop."
                    )
        failure = f"{len(self.failed_batch_videos)} video(s) failed; see Log" if self.failed_batch_videos else ""
        parts = [part for part in (failure, self.current_video_label, self.current_stage_label) if part]
        if parts:
            action = " — ".join(parts)
            self.progress.set_action(action)

    def _select_video_by_name(self, name: str) -> None:
        was_selecting = self._selecting_batch_video
        self._selecting_batch_video = True
        try:
            for row in range(self.video_table.rowCount()):
                if self.video_table.item(row, 0).text() == name:
                    self.video_table.setCurrentCell(row, 0)
                    self.video_table.selectRow(row)
                    self.video_table.scrollToItem(self.video_table.item(row, 0))
                    return
        finally:
            self._selecting_batch_video = was_selecting

    def _batch_finished(self, exit_code: int, _exit_status) -> None:
        self._read_process_output(self.batch_process)
        self._read_process_output(self.batch_process, True)
        for pending in self._progress_output.values():
            if pending:
                self._parse_progress(pending)
        self.batch_process = None
        message = "Done." if exit_code == 0 else f"Finished with errors/skips (exit code {exit_code})."
        used_ollama, marker_error = self._consume_ollama_usage()
        if marker_error:
            self._ollama_run = None
            self._model_unload_finished(message, marker_error)
            return
        if used_ollama and self._ollama_run:
            host, model = self._ollama_run
            self._ollama_run = None
            url = QUrl(host.rstrip("/") + "/api/generate")
            if not url.isValid() or url.scheme() not in ("http", "https") or not url.host():
                self._model_unload_finished(message, f"Invalid Ollama host: {host}")
                return
            request = QNetworkRequest(url)
            request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
            request.setTransferTimeout(10000)
            payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
            self.progress.set_action("Unloading local AI model…")
            self.stop_button.setEnabled(False)
            reply = self._ollama_network.post(request, QByteArray(payload))
            self._ollama_reply = reply
            reply.finished.connect(lambda: self._handle_model_unload(reply, message))
            return
        self._ollama_run = None
        self._finish_batch(message)

    def _consume_ollama_usage(self) -> tuple[bool, str]:
        marker_dir = self._ollama_marker_dir
        self._ollama_marker_dir = None
        if marker_dir is None:
            return False, ""
        error = ""
        try:
            (Path(marker_dir.name) / "used").stat()
            used = True
        except FileNotFoundError:
            used = False
        except OSError as exc:
            used = False
            error = f"Could not check AI model usage: {exc}"
        try:
            marker_dir.cleanup()
        except OSError as exc:
            self._append_log(f"\n[warn] Could not remove AI cleanup marker: {exc}\n")
        return used, error

    def _handle_model_unload(self, reply: QNetworkReply, message: str) -> None:
        error = "" if reply.error() == QNetworkReply.NoError else reply.errorString()
        if not error:
            try:
                data = json.loads(bytes(reply.readAll()).decode("utf-8"))
                if not isinstance(data, dict) or data.get("done") is not True or data.get("done_reason") != "unload":
                    error = "Ollama did not confirm the unload."
            except (UnicodeDecodeError, ValueError):
                error = "Ollama returned an invalid unload response."
        self._ollama_reply = None
        reply.deleteLater()
        self._model_unload_finished(message, error)

    def _model_unload_finished(self, message: str, error: str) -> None:
        if error:
            self._append_log(f"\n[warn] Could not unload the local AI model: {error}\n")
            message += " Model unload failed; see Log."
            if self._close_after_model_unload:
                QMessageBox.warning(self, "AI model", f"Could not unload the local AI model:\n{error}")
        else:
            self._append_log("\n[info] Local AI model unloaded.\n")
        self._finish_batch(message)
        if error:
            self.show_log()

    def _finish_batch(self, message: str) -> None:
        self._set_running(False)
        self.ocr_status_label.setText(message)
        self.progress.set_action(message)
        self.refresh_videos()
        if self._close_after_model_unload:
            self._close_after_model_unload = False
            QTimer.singleShot(0, self.close)

    def _process_error(self, error) -> None:
        if self.batch_process and error == QProcess.FailedToStart:
            error_message = self.batch_process.errorString()
            QMessageBox.critical(self, "Could not start OCR", error_message)
            self.batch_process = None
            self._ollama_run = None
            self._consume_ollama_usage()
            self._set_running(False)
            self.ocr_status_label.setText("OCR failed to start")
            self.progress.set_action("Could not start OCR.")
            self.progress.setToolTip(error_message)

    def _set_running(self, running: bool) -> None:
        for widget in (
            self.project_edit, self.project_browse, self.refresh_button,
            self.output_project, self.output_next_to, self.output_format, self.engine, self.language,
            self.consensus, self.fps, self.limit_segments, self.new_version,
            self.resume_existing, self.llm_correct, self.llm_model, self.llm_host, self.glossary, self.glossary_browse,
            self.glossary_clear, self.reocr_flagged, self.training_collect, self.training_dir,
            self.training_browse, self.build_dataset_button, self.learn_button, self.crop_button,
            self.select_all_button, self.select_none_button, self.select_missing_button, self.run_button,
            self.run_from_position_button, self.process_caption_button,
        ):
            widget.setEnabled(not running)
        for row in range(self.video_table.rowCount()):
            item = self.video_table.item(row, 0)
            if item is not None:
                flags = item.flags()
                item.setFlags(flags & ~Qt.ItemIsUserCheckable if running else flags | Qt.ItemIsUserCheckable)
        self.stop_button.setEnabled(running)
        if running:
            self._show_action_log()
        else:
            self._hide_action_log_if_idle()

    def stop_batch(self) -> None:
        if self.batch_process and self.batch_process.state() != QProcess.NotRunning:
            self.batch_process.kill()
            self.progress.set_action("Stopping…")

    def show_log(self) -> None:
        self.log_dock.show()
        self.log_dock.raise_()
        if self.log_dock.isFloating():
            self.log_dock.activateWindow()

    def _show_action_log(self) -> None:
        self.log_dock.setFloating(False)
        self.log_dock.show()

    def _hide_action_log_if_idle(self) -> None:
        if self.batch_process is None and self.aux_process is None:
            self.log_dock.hide()

    def _append_log(self, text: str) -> None:
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def pick_crop(self) -> None:
        self.crop_queue = self._checked_videos()
        if not self.crop_queue:
            QMessageBox.warning(self, "Pick crop", "Check at least one video first.")
            return
        if not self._require_python("Pick crop"):
            return
        folders = self._project_folders()
        folders["crops"].mkdir(parents=True, exist_ok=True)
        self._start_next_crop()

    def _start_next_crop(self, _exit_code: int = 0) -> None:
        if not self.crop_queue:
            self.refresh_videos()
            return
        video = self.crop_queue.pop(0)
        crop = self._project_folders()["crops"] / f"{video.stem}.txt"
        crop_args = [str(resource_path("select_crop.py")), str(video), "--out", str(crop)]
        if self.settings.get("DarkMode"):
            crop_args.append("--dark-mode")
        self._start_aux_process(
            self.python,
            crop_args,
            f"Pick crop: {video.name}",
            on_finished=self._start_next_crop,
        )

    def open_settings(self) -> None:
        dialog = SettingsDialog(self, self.settings)
        if dialog.exec() == QDialog.Accepted:
            values = dialog.values()
            pending_ass = values.pop("_PendingAssDataset", None)
            pending_train = values.pop("_PendingFineTune", None)
            dataset_dir = values.get("SuryaDatasetDir", "").strip()
            if dataset_dir and not is_within_project(Path(dataset_dir), self._base()):
                QMessageBox.warning(
                    self, "OCR settings",
                    "The training dataset must be inside the selected project folder.",
                )
                return
            for key in ("SuryaCheckpoint", "SuryaDatasetDir"):
                value = values.get(key, "")
                if value and not Path(value).expanduser().is_absolute():
                    values[key] = str((self._base() / value).resolve())
            try:
                if not values["OpenAiApiKey"]:
                    remove_legacy_api_key(config_path())
                save_openai_key(values["OpenAiApiKey"])
                remove_legacy_api_key(config_path())
            except (OSError, ValueError) as exc:
                self._secret_storage_error = True
                QMessageBox.critical(
                    self, "OpenAI key storage",
                    f"Could not securely save the OpenAI key or remove the old plaintext copy:\n{exc}",
                )
                return
            self._secret_storage_error = False
            self.settings.update(values)
            self._apply_engine_state()
            if not self._save_settings() or not self._save_project_settings():
                return
            if pending_ass:
                self._build_ass_dataset(pending_ass)
            if pending_train:
                self._start_fine_tune(pending_train)

    def _start_aux_process(self, program: str, args: list[str], title: str, on_finished=None) -> None:
        if self.aux_process and self.aux_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "Task running", "Wait for the current auxiliary task to finish.")
            return
        process = QProcess(self)
        process.setProgram(program)
        process.setArguments(args)
        process.setWorkingDirectory(str(resource_path(".")))
        process.readyReadStandardOutput.connect(
            lambda: self._append_log(bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        )
        process.readyReadStandardError.connect(
            lambda: self._append_log(bytes(process.readAllStandardError()).decode("utf-8", errors="replace"))
        )
        def finish(code, _status):
            self._append_log(f"\n{title} finished (exit {code}).\n")
            if not self.batch_process:
                self.progress.set_action(f"{title} finished (exit {code}).")
            if self.temp_mapping and self.temp_mapping.exists() and title == "Build training dataset":
                self.temp_mapping.unlink()
                self.temp_mapping = None
            self.aux_process = None
            if on_finished:
                on_finished(code)
            self._hide_action_log_if_idle()

        def process_error(error):
            self._append_log(f"\n{title}: {process.errorString()}\n")
            if error == QProcess.FailedToStart:
                if not self.batch_process:
                    self.progress.set_action(f"Could not start {title}.")
                if self.temp_mapping and self.temp_mapping.exists() and title == "Build training dataset":
                    self.temp_mapping.unlink()
                    self.temp_mapping = None
                self.aux_process = None
                if on_finished:
                    on_finished(-1)
                self._hide_action_log_if_idle()

        process.finished.connect(finish)
        process.errorOccurred.connect(process_error)
        self.aux_process = process
        self._show_action_log()
        self._append_log(f"\n{title}\n")
        if not self.batch_process:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.set_action(title)
        process.start()

    def _build_ass_dataset(self, pair: dict) -> None:
        if not self._require_python("Build dataset from ASS"):
            return
        base = self._base()
        training_root = Path(
            self.training_dir.text().strip()
            or self._project_folders()["training_data"]
        )
        if not is_within_project(training_root, base):
            QMessageBox.warning(
                self, "Build dataset from ASS",
                "Training data must be inside the selected project folder.",
            )
            return
        training_root.mkdir(parents=True, exist_ok=True)
        from datetime import datetime

        output = training_root / f"_dataset_from_ass_{datetime.now():%Y%m%d_%H%M%S}"

        def finish_dataset(exit_code: int) -> None:
            metadata = output / "metadata.jsonl"
            if exit_code == 0 and metadata.is_file() and metadata.stat().st_size:
                self.settings["SuryaDatasetDir"] = str(output)
                if self._save_project_settings():
                    QMessageBox.information(self, "ASS dataset", f"Dataset created:\n{output}")
            else:
                QMessageBox.warning(
                    self,
                    "ASS dataset",
                    f"Dataset build failed or produced no examples. See the log.\n{output}",
                )

        self._start_aux_process(
            self.python,
            [
                str(resource_path("build_training_pairs_from_ass.py")),
                "--videos-dir", str(self._project_folders()["videos"]),
                "--crops-dir", str(self._project_folders()["crops"]),
                "--output-dir", str(output),
                "--ass-file", pair["ass"],
                "--video-file", pair["video"],
            ],
            "Build dataset from ASS",
            on_finished=finish_dataset,
        )

    def _start_fine_tune(self, options: dict) -> None:
        if not self._require_python("Fine-tune Surya"):
            return
        training_root = Path(
            self.training_dir.text().strip()
            or self._project_folders()["training_data"]
        )
        if not is_within_project(Path(options["dataset"]), self._base()) or not is_within_project(
            training_root, self._base()
        ):
            QMessageBox.warning(
                self, "Fine-tune Surya",
                "The dataset and fine-tuning output must be inside the selected project folder.",
            )
            return
        prior_versions = []
        for folder in training_root.glob("surya_v*"):
            match = re.search(r"_v(\d+)$", folder.name)
            if folder.is_dir() and match:
                prior_versions.append(int(match.group(1)))
        output = training_root / f"surya_v{max(prior_versions, default=0) + 1:03d}"
        script = str(resource_path("fine_tune_surya.py"))
        validation_args = [
            self.python,
            script,
            "--dataset-dir",
            options["dataset"],
            "--output-dir",
            str(output),
            "--max-steps",
            "0",
        ]
        try:
            validation = subprocess.run(
                validation_args, capture_output=True, text=True, timeout=60
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            QMessageBox.critical(self, "Fine-tune Surya", f"Could not validate the dataset:\n{exc}")
            return
        validation_output = "\n".join(
            part.strip() for part in (validation.stdout, validation.stderr) if part.strip()
        )
        if validation.returncode != 0:
            QMessageBox.warning(
                self,
                "Fine-tune Surya",
                f"Training dataset validation failed:\n{validation_output}",
            )
            return
        self._append_log(validation_output + "\n")
        try:
            gpu_check = subprocess.run(
                [
                    self.python,
                    "-c",
                    "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            QMessageBox.critical(self, "Fine-tune Surya", f"Could not check the PyTorch runtime:\n{exc}")
            return
        if gpu_check.returncode != 0:
            QMessageBox.critical(
                self,
                "Fine-tune Surya",
                f"Could not check the Python/PyTorch training environment:\n{gpu_check.stderr.strip()}",
            )
            return
        if gpu_check.stdout.strip() != "cuda":
            choice = QMessageBox.warning(
                self,
                "CPU-only fine-tuning",
                "No CUDA GPU was detected. Fine-tuning may be extremely slow or run out of memory on CPU. Continue anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                return
        self._start_aux_process(
            self.python,
            [
                script,
                "--dataset-dir", options["dataset"],
                "--output-dir", str(output),
                "--epochs", str(options["epochs"]),
                "--batch-size", str(options["batch_size"]),
                "--gradient-accumulation", str(options["gradient_accumulation"]),
                "--learning-rate", str(options["learning_rate"]),
            ],
            f"Fine-tune Surya to {output}",
        )

    def build_training_dataset(self) -> None:
        base = self._base()
        folders = self._project_folders()
        training_dir = Path(self.training_dir.text().strip())
        if not self._require_python("Build dataset"):
            return
        if not is_within_project(training_dir, base):
            QMessageBox.warning(
                self, "Build dataset",
                "Training data must be inside the selected project folder.",
            )
            return
        if not training_dir.is_dir():
            QMessageBox.warning(self, "Build dataset", "Choose an existing training-data folder and Python runtime.")
            return
        if self.aux_process and self.aux_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "Task running", "Wait for the current auxiliary task to finish.")
            return
        video_dirs = [
            path for path in training_dir.iterdir()
            if path.is_dir() and (path / "manifest.jsonl").is_file()
        ]
        if not video_dirs:
            QMessageBox.warning(self, "Build dataset", "No per-video manifest.jsonl found.")
            return
        mapping = {}
        for video_dir in video_dirs:
            basename = video_dir.name
            videos = [p for p in folders["videos"].glob("*") if p.is_file() and p.stem == basename]
            video_dir_path = videos[0].parent if videos else folders["videos"]
            output = latest_subtitle(
                self._output_folder(video_dir_path), basename, self.output_format.currentText().lower()
            )
            mapping[basename] = str(output) if output else ""
        temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False)
        with temp:
            json.dump(mapping, temp, ensure_ascii=False)
        self.temp_mapping = Path(temp.name)
        self._start_aux_process(
            self.python,
            [
                str(resource_path("build_training_dataset.py")),
                "--training-data-dir", str(training_dir),
                "--mapping", str(self.temp_mapping),
                "--output-dir", str(training_dir / "_dataset"),
            ],
            "Build training dataset",
        )

    def learn_from_subtitles(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose reviewed *_learn subtitles", str(self._project_folders()["subtitles"]),
            "Learn subtitles (*_learn.srt *_learn.ass)",
        )
        if not files:
            return
        if any(not is_within_project(Path(path), self._base()) for path in files):
            QMessageBox.warning(
                self, "Learn",
                "Choose reviewed subtitles inside the selected project folder.",
            )
            return
        if any(not Path(path).stem.endswith("_learn") for path in files):
            QMessageBox.warning(self, "Learn", "Each selected file must end in _learn before its extension.")
            return
        if not self._require_python("Learn from subtitles"):
            return
        training_root = Path(
            self.training_dir.text().strip()
            or self._project_folders()["training_data"]
        )
        if not is_within_project(training_root, self._base()):
            QMessageBox.warning(
                self, "Learn",
                "Training data must be inside the selected project folder.",
            )
            return
        training_root.mkdir(parents=True, exist_ok=True)
        prior_versions = []
        prior = []
        for folder in training_root.glob("_learned_dataset_v*"):
            match = re.search(r"_v(\d+)$", folder.name)
            if folder.is_dir() and match:
                prior_versions.append((int(match.group(1)), folder))
        latest_version = max(prior_versions, default=(0, None), key=lambda item: item[0])
        version = latest_version[0] + 1
        out = training_root / f"_learned_dataset_v{version:03d}"
        args = [
            str(resource_path("build_learn_dataset.py")),
            "--subtitle-files", *files,
            "--videos-dir", str(self._project_folders()["videos"]),
            "--crops-dir", str(self._project_folders()["crops"]),
            "--output-dir", str(out),
        ]
        seed_dirs = []
        for seed_name in ("_dataset", "_dataset_from_ass"):
            seed = training_root / seed_name
            if (seed / "metadata.jsonl").is_file():
                seed_dirs.append(seed)
        configured_dataset = self.settings.get("SuryaDatasetDir")
        if configured_dataset and (Path(configured_dataset) / "metadata.jsonl").is_file():
            seed_dirs.append(Path(configured_dataset))
        if latest_version[1]:
            seed_dirs.append(latest_version[1])
        for seed in dict.fromkeys(seed_dirs):
            args.extend(["--seed-dataset", str(seed)])
        self._start_aux_process(self.python, args, "Learn from reviewed subtitles")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._ollama_reply is not None:
            self._close_after_model_unload = True
            event.ignore()
            return
        if not self._confirm_unsaved_changes():
            event.ignore()
            return
        self._cancel_crop_capture()
        if self.batch_process and self.batch_process.state() != QProcess.NotRunning:
            choice = QMessageBox.question(
                self, "OCR is running", "Stop the current batch and exit?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                event.ignore()
                return
            self.batch_process.kill()
            self.batch_process.waitForFinished(3000)
            if self._ollama_reply is not None:
                self._close_after_model_unload = True
                event.ignore()
                return
        if self.aux_process and self.aux_process.state() != QProcess.NotRunning:
            choice = QMessageBox.question(
                self, "Task is running", "Stop the current task and exit?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                event.ignore()
                return
            self.aux_process.kill()
            self.aux_process.waitForFinished(3000)
        self.fixed_dirty = False
        self.editor_timer.stop()
        if self.temp_mapping and self.temp_mapping.exists():
            self.temp_mapping.unlink()
        self.media_player.stop()
        self.media_player.setSource(QUrl())
        if self.project_override is None and not self._startup_project_pending:
            self._save_settings()
            if not self._project_settings_load_failed:
                self._save_project_settings()
        event.accept()


def main() -> int:
    if "--version" in sys.argv[1:]:
        print(__version__)
        return 0
    if "--smoke-test" in sys.argv:
        app = QApplication([])
        if getattr(sys, "frozen", False):
            expected_root = Path(sys.executable).resolve().parent.parent.parent
            if application_root() != expected_root:
                raise RuntimeError("The packaged app resolved an unexpected project root.")
            expected_data_root = expected_root / "bin"
            if config_path() != expected_data_root / ".user-data" / "config.json":
                raise RuntimeError("The packaged app resolved an unexpected settings path.")
            if model_cache_path() != expected_data_root / "models":
                raise RuntimeError("The packaged app resolved an unexpected model-cache path.")
        with tempfile.TemporaryDirectory(prefix="zimbo-gui-test-") as temp_dir:
            base = Path(temp_dir)
            welcome = WelcomeDialog()
            if (
                welcome.new_project_button.text() != "Create New Project"
                or welcome.open_project_button.text() != "Open Existing Project…"
            ):
                raise RuntimeError("The launch welcome choices are missing.")
            if welcome.windowIcon().pixmap(24, 24).isNull():
                raise RuntimeError("The welcome window icon could not be loaded.")
            last_project_path = base / "Previous_zimboproject.json"
            last_project_path.write_text("{}", encoding="utf-8")
            last_project_welcome = WelcomeDialog(last_project_path)
            if not last_project_welcome.open_last_project_button.isEnabled():
                raise RuntimeError("The welcome window did not enable the last-project choice.")
            last_project_welcome.choose_last_project()
            if (
                last_project_welcome.choice != "open"
                or last_project_welcome.project_file != last_project_path.resolve()
            ):
                raise RuntimeError("The welcome window did not open the remembered project.")
            welcome.choose_new_project()
            if welcome.choice != "new":
                raise RuntimeError("The welcome window failed to choose New Project.")
            (base / "videos").mkdir()
            (base / "subtitles").mkdir()
            (base / "videos" / "Episode.mp4").write_bytes(b"")
            (base / "subtitles" / "Episode_v001.ass").write_text(
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,A caption\n"
                "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,Second caption\n",
                encoding="utf-8",
            )
            window = MainWindow(project_override=base)
            if window.about_action.text() != "About Zimbo":
                raise RuntimeError("The Help > About Zimbo action is missing.")
            if __version__ not in window.windowTitle():
                raise RuntimeError("The application version is not shown in the window title.")
            if not resource_path("Zimbo_About.png").is_file():
                raise RuntimeError("The About dialog image is unavailable.")
            if (
                window.windowIcon().pixmap(24, 24).isNull()
                or window.title_bar.icon_label.pixmap().isNull()
            ):
                raise RuntimeError("The main window title-bar icon could not be loaded.")
            if window.new_project_action.text() != "New Project":
                raise RuntimeError("The Project menu is missing the New Project action.")
            menu_names = [
                action.text() for action in window.main_menubar.actions()
                if action.text()
            ]
            if menu_names.index("Window") != menu_names.index("View") + 1:
                raise RuntimeError("The Window menu is not a top-level menu after View.")
            if window.ocr_dialog.windowTitle() != "OCR Options" or window.training_dialog.windowTitle() != "Training":
                raise RuntimeError("The Options menu dialogs were not initialized.")
            if not window.video_toggle.isCheckable() or not window.title_bar.dark_toggle.isCheckable():
                raise RuntimeError("The collapsible video list or dark-mode switch is unavailable.")
            if (
                window.title_bar.close_button.width() != 46
                or window.title_bar.maximize_button.text() != "\ue922"
            ):
                raise RuntimeError("The Windows-style title controls were not initialized.")
            window.title_bar.toggle_maximized()
            if window.title_bar.maximize_button.text() != "\ue923":
                raise RuntimeError("The maximize control did not switch to Restore.")
            window.title_bar.toggle_maximized()
            if window.title_bar.maximize_button.text() != "\ue922":
                raise RuntimeError("The Restore control did not switch back to Maximize.")
            window.set_dark_mode(True)
            if (
                "#25282d" not in app.styleSheet()
                or "#202124" not in window.title_bar.styleSheet()
                or "alternate-background-color: #292d33" not in app.styleSheet()
            ):
                raise RuntimeError("The dark-mode palette or alternating table colors were not applied.")
            window.set_dark_mode(False)
            if "#f3f3f3" not in window.title_bar.styleSheet():
                raise RuntimeError("The light title-bar colors were not restored.")
            if window.video_table.rowCount() != 1 or window.generated_grid.rowCount() != 2:
                raise RuntimeError("The GUI failed to load the sample video and subtitle.")
            generated_path = window.current_generated
            fixed_path = window.current_fixed
            if generated_path is None or fixed_path is None:
                raise RuntimeError("The GUI did not resolve the sample subtitle paths.")
            if generated_path.suffix.lower() != ".ass":
                raise RuntimeError("The GUI failed to fall back to the available subtitle format.")
            player_source = window.media_player.source().toLocalFile()
            if not player_source or Path(player_source).resolve() != (
                base / "videos" / "Episode.mp4"
            ).resolve():
                raise RuntimeError("The selected video was not loaded into the player.")
            if fixed_path.exists() or window.fixed_grid.rowCount() != 2:
                raise RuntimeError("The GUI failed to stage the subtitle without creating _fixed.")
            window._update_player_subtitle(1500)
            if window.video_widget.subtitle != "\u202bA caption":
                raise RuntimeError("The active _fixed subtitle was not selected for video display.")
            window.autoselect_my_subtitle.setChecked(True)
            window._update_player_subtitle(1500)
            if window.fixed_grid.currentRow() != 0:
                raise RuntimeError("Playback did not auto-select the active My Subtitle cue.")
            window._update_player_subtitle(2500)
            if window.video_widget.subtitle:
                raise RuntimeError("The _fixed subtitle remained visible outside its cue timing.")
            if any(
                window.generated_grid.rowHeight(row) != window.fixed_grid.rowHeight(row)
                for row in range(2)
            ):
                raise RuntimeError("Generated and _fixed cue row heights are not aligned.")
            window.generated_grid.setCurrentCell(1, 0)
            if window.fixed_grid.currentRow() != 1 or not window.copy_generated_button.isEnabled():
                raise RuntimeError("The generated and _fixed cue rows did not stay aligned.")
            if (
                not window.fixed_caption_editor.isEnabled()
                or window.fixed_caption_editor.toPlainText() != "\u202bSecond caption"
            ):
                raise RuntimeError("The selected _fixed caption was not loaded into its editor.")
            window._update_generated_crop_preview(1)
            if window.generated_crop_preview.text() != "No PNG is available for this caption.":
                raise RuntimeError("The crop preview did not explain that this cue has no PNG.")
            retained_frames = generated_path.parent / "_frames_tmp_Episode"
            retained_frames.mkdir()
            retained_frame = QPixmap(48, 24)
            retained_frame.fill(QColor("#c84242"))
            retained_frame_path = retained_frames / "f_000018.png"
            if not retained_frame.save(str(retained_frame_path)):
                raise RuntimeError("The GUI smoke test could not create a retained OCR frame.")
            window._update_generated_crop_preview(1)
            if window.generated_crop_preview._source_pixmap.isNull():
                raise RuntimeError("The retained OCR frame was not displayed for its caption.")
            window._parse_progress(
                f"[review 1/2] 0:00:01 --> 0:00:02\n"
                f"frames: {retained_frame_path}\n"
                f"[1/2] 50.0% | elapsed 1s | avg 1.0s/seg | ETA 1s | kept 1 entries"
            )
            if window.ocr_status_label.text() != "Processing subtitle 1 of 2":
                raise RuntimeError("The OCR subtitle progress counter was not updated.")
            if window.processing_crop_preview._source_pixmap.isNull():
                raise RuntimeError("The OCR processing crop preview was not updated.")
            if load_caption_crop(base, generated_path, 2) is None:
                raise RuntimeError("The retained OCR frame was not saved to project metadata.")
            generated_caption = window.generated_grid.item(1, 3)
            if generated_caption is None:
                raise RuntimeError("The generated caption row is missing.")
            generated_caption.setText("Copied caption")
            window.copy_generated_button.click()
            if fixed_path.exists() or window.fixed_grid.item(1, 3).text() != "\u202bCopied caption":
                raise RuntimeError("Populate failed to stage the matching cue.")
            window.fixed_caption_editor.setPlainText("Edited in the caption box")
            window.save_fixed_button.click()
            if read_document(fixed_path)["entries"][1]["text"] != "Edited in the caption box":
                raise RuntimeError("The caption text box did not save its selected _fixed cue.")
            if read_document(generated_path)["entries"][1]["text"] != "Second caption":
                raise RuntimeError("Copying a cue changed the read-only generated subtitle.")
            frame_path = base / "ocr-frame.png"
            frame = QPixmap(48, 24)
            frame.fill(QColor("#c84242"))
            if not frame.save(str(frame_path)):
                raise RuntimeError("The GUI smoke test could not create its sample OCR crop.")
            write_caption_crop_mapping(
                base / "metadata",
                generated_path,
                base / "videos" / "Episode.mp4",
                [
                    (1.0, 2.0, "A caption", str(frame_path)),
                    (3.0, 4.0, "Second caption", str(frame_path)),
                ],
            )
            window._update_generated_crop_preview(1)
            if window.generated_crop_preview._source_pixmap.isNull():
                raise RuntimeError("The selected generated caption's OCR crop was not displayed.")
            previous_video_loader = window._load_selected_video
            window.current_player_video = None
            window._load_selected_video = lambda _video: None
            window.open_video_at_caption(1, from_generated=True)
            window._load_selected_video = previous_video_loader
            window.current_player_video = base / "videos" / "Episode.mp4"
            if window.pending_playback_seek != 3000:
                raise RuntimeError("Double-clicking a subtitle did not seek to its start.")
            window.fixed_grid.setCurrentCell(0, 0)
            window.delete_fixed_cue()
            if (
                window.fixed_grid.item(0, 3).text() != "[Deleted]"
                or [entry["text"] for entry in read_document(fixed_path)["entries"]]
                != ["\u202bA caption", "Edited in the caption box"]
            ):
                raise RuntimeError("Toggling a cue did not stage its deletion.")
            if window.fixed_external_conflict:
                raise RuntimeError("Deleting a cue was incorrectly treated as an external file change.")
            window.save_fixed_button.click()
            window.reload_fixed()
            if window.fixed_grid.item(0, 3).text() != "[Deleted]":
                raise RuntimeError("The deleted cue placeholder did not survive reloading.")
            window.generated_grid.setCurrentCell(0, 0)
            if not window.copy_generated_button.isEnabled():
                raise RuntimeError("Populate remained disabled on a deleted cue.")
            window.copy_generated_button.click()
            window.save_fixed_button.click()
            restored_entries = read_document(fixed_path)["entries"]
            if (
                [entry["text"] for entry in restored_entries]
                != ["\u202bA caption", "Edited in the caption box"]
                or 1 in window.deleted_cues
                or window.fixed_grid.item(0, 3).text() != "\u202bA caption"
            ):
                raise RuntimeError("Populate did not restore the deleted cue in its original position.")
            window.fixed_grid.setCurrentCell(-1, -1)
            if window.fixed_caption_editor.isEnabled():
                raise RuntimeError("The _fixed caption editor remained enabled without a selection.")
            previous_project_file = base / "config" / "previous-project.json"
            save_project_settings(
                previous_project_file, default_project_settings(base)
            )
            window.project_name_edit.setText("SmokeProject")
            project_file = base / "config" / project_json_filename("SmokeProject")
            videos_folder = base / "media" / "videos"
            window.project_file_edit.setText(str(previous_project_file))
            window.folder_edits["VideosFolder"].setText(str(videos_folder))
            window.folder_edits["LogsFolder"].clear()
            window.accept_project_settings()
            if previous_project_file.exists():
                raise RuntimeError("The previous project JSON was not renamed.")
            saved_project = load_project_settings(project_file)
            if saved_project["ProjectName"] != "SmokeProject":
                raise RuntimeError("The project name was not persisted.")
            if Path(saved_project["VideosFolder"]) != videos_folder.resolve():
                raise RuntimeError("The GUI failed to save project-specific folder settings.")
            if Path(saved_project["LogsFolder"]) != (base / "logs").resolve():
                raise RuntimeError("The GUI failed to default an omitted project folder.")
            window.close()
        print("PySide6 GUI smoke test passed.")
        return 0

    app = QApplication(sys.argv)
    while True:
        welcome = WelcomeDialog(last_project_file_from_settings(), welcome_dark_mode())
        if welcome.exec() != QDialog.DialogCode.Accepted:
            return 0
        if welcome.choice == "new":
            window = MainWindow(start_new_project=True)
            window.showMaximized()
            if not window.open_project_settings(new_project=True):
                window.close()
                continue
        elif welcome.choice == "open" and welcome.project_file is not None:
            window = MainWindow(startup_project_file=welcome.project_file)
            if window._project_settings_load_failed:
                window.close()
                continue
            window.showMaximized()
        else:
            continue
        return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
