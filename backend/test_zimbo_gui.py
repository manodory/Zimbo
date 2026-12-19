import json
import tempfile
import unittest
from subprocess import CompletedProcess
from pathlib import Path
from unittest.mock import patch

from PySide6.QtGui import QColor, QImage
from PySide6.QtMultimedia import QVideoFrame
from PySide6.QtWidgets import QApplication

from zimbo_gui import (
    ClickableVideoWidget,
    application_root,
    config_path,
    default_project_settings,
    latest_subtitle,
    latest_versioned_file,
    load_project_settings,
    last_project_file_from_settings,
    model_cache_path,
    next_versioned_output,
    project_json_filename,
    project_folders,
    project_settings_path,
    python_runtime_error,
    save_project_settings,
)


class VideoRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_subtitle_is_painted_over_the_video_and_cleared(self):
        widget = ClickableVideoWidget()
        widget.resize(400, 200)
        frame_image = QImage(400, 200, QImage.Format.Format_RGB32)
        frame_image.fill(QColor("#264e75"))
        widget._set_video_frame(QVideoFrame(frame_image))
        widget.show()
        self.app.processEvents()
        without_subtitle = widget.grab().toImage()

        widget.set_subtitle("Fixed caption")
        self.app.processEvents()
        with_subtitle = widget.grab().toImage()
        self.assertEqual(without_subtitle.pixelColor(20, 20), QColor("#264e75"))
        self.assertTrue(any(
            with_subtitle.pixelColor(x, y) != without_subtitle.pixelColor(x, y)
            for y in range(140, 190)
            for x in range(80, 320)
        ))

        widget.set_subtitle("")
        self.app.processEvents()
        self.assertEqual(widget.grab().toImage(), without_subtitle)
        widget.close()


class ZimboGuiPathTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_latest_versioned_file_uses_numeric_version_order(self):
        (self.folder / "Episode_v002.srt").touch()
        (self.folder / "Episode_v010.srt").touch()
        (self.folder / "Episode_v099_fixed.srt").touch()

        self.assertEqual(
            latest_versioned_file(self.folder, "Episode", "srt").name,
            "Episode_v010.srt",
        )

    def test_editor_prefers_selected_format_then_falls_back_to_other(self):
        ass = self.folder / "Episode_v001.ass"
        ass.touch()

        self.assertEqual(latest_subtitle(self.folder, "Episode", "srt"), ass)
        srt = self.folder / "Episode_v002.srt"
        srt.touch()
        self.assertEqual(latest_subtitle(self.folder, "Episode", "srt"), srt)

    def test_project_data_folders_are_resolved_from_selected_project(self):
        folders = project_folders(self.folder)

        self.assertEqual(folders["videos"], self.folder / "videos")
        self.assertEqual(folders["subtitles"], self.folder / "subtitles")
        self.assertEqual(folders["crops"], self.folder / "crops")
        self.assertEqual(folders["training_data"], self.folder / "training_data")

    def test_project_name_sets_default_project_json_filename(self):
        settings = default_project_settings(self.folder)

        self.assertEqual(settings["ProjectName"], self.folder.name)
        self.assertEqual(
            project_settings_path(self.folder).name,
            f"{self.folder.name}_zimboproject.json",
        )
        self.assertEqual(
            project_json_filename("My OCR Project"),
            "My OCR Project_zimboproject.json",
        )
        with self.assertRaisesRegex(ValueError, "valid Windows file name"):
            project_json_filename("bad/name")

    def test_project_settings_round_trip_project_paths_as_relative(self):
        training_dir = self.folder / "training_data"
        dataset_dir = training_dir / "_dataset"
        checkpoint_dir = self.folder.parent / f"{self.folder.name}-checkpoint"
        settings = default_project_settings(self.folder)
        settings.update(
            {
                "TrainingDataDir": str(training_dir),
                "ProjectName": "Reviewed Episodes",
                "SuryaDatasetDir": str(dataset_dir),
                "SuryaCheckpoint": str(checkpoint_dir),
                "OpenAiApiKey": "not-a-project-setting",
            }
        )
        project_file = project_settings_path(self.folder, "Reviewed Episodes")

        path = save_project_settings(project_file, settings)
        saved = json.loads(path.read_text(encoding="utf-8"))
        loaded = load_project_settings(project_file)

        self.assertEqual(path, project_file)
        self.assertFalse(Path(saved["ProjectFolder"]).is_absolute())
        self.assertFalse(Path(saved["TrainingDataDir"]).is_absolute())
        self.assertFalse(Path(saved["SuryaDatasetDir"]).is_absolute())
        self.assertEqual(loaded["TrainingDataDir"], str(training_dir.resolve()))
        self.assertEqual(loaded["ProjectName"], "Reviewed Episodes")
        self.assertEqual(loaded["SuryaDatasetDir"], str(dataset_dir.resolve()))
        self.assertEqual(loaded["SuryaCheckpoint"], str(checkpoint_dir.resolve()))
        self.assertNotIn("OpenAiApiKey", saved)

    def test_project_json_can_live_outside_the_project_folder(self):
        videos = self.folder / "media" / "videos"
        settings = default_project_settings(self.folder)
        settings["VideosFolder"] = str(videos)
        project_file = (
            self.folder.parent
            / "project-configs"
            / project_json_filename(settings["ProjectName"])
        )

        save_project_settings(project_file, settings)
        saved = json.loads(project_file.read_text(encoding="utf-8"))
        loaded = load_project_settings(project_file)

        self.assertFalse(Path(saved["ProjectFolder"]).is_absolute())
        self.assertFalse(Path(saved["VideosFolder"]).is_absolute())
        self.assertEqual(loaded["ProjectFolder"], str(self.folder.resolve()))
        self.assertEqual(loaded["VideosFolder"], str(videos.resolve()))

    def test_project_settings_reject_training_data_outside_project(self):
        settings = default_project_settings(self.folder)
        settings["TrainingDataDir"] = str(self.folder.parent / "training_data")
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            save_project_settings(
                project_settings_path(self.folder),
                settings,
            )

    def test_project_file_rejects_training_data_path_outside_project(self):
        project_file = project_settings_path(self.folder)
        project_file.write_text(
            json.dumps({"TrainingDataDir": str(self.folder.parent / "training_data")}),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "must stay inside"):
            load_project_settings(project_file)

    def test_next_version_is_based_only_on_requested_format(self):
        (self.folder / "Episode_v005.ass").touch()
        (self.folder / "Episode_v002.srt").touch()

        self.assertEqual(
            next_versioned_output(self.folder, "Episode", "srt").name,
            "Episode_v003.srt",
        )

    def test_application_root_is_source_folder_when_not_packaged(self):
        self.assertEqual(application_root(), Path(__file__).resolve().parent)
        root = Path(__file__).resolve().parent
        self.assertEqual(
            config_path(),
            root / ".user-data" / "SubsOCRExtract_Batch" / "config.json",
        )
        self.assertEqual(model_cache_path(), root / "models")

    def test_last_project_file_is_read_from_application_settings(self):
        project_file = self.folder / "LastProject_zimboproject.json"
        project_file.touch()
        settings_file = self.folder / "config.json"
        settings_file.write_text(
            json.dumps({"ProjectFile": str(project_file)}), encoding="utf-8"
        )

        with patch("zimbo_gui.config_path", return_value=settings_file):
            self.assertEqual(last_project_file_from_settings(), project_file.resolve())

        settings_file.write_text(
            json.dumps({"ProjectFile": str(self.folder / "moved.json")}),
            encoding="utf-8",
        )
        with patch("zimbo_gui.config_path", return_value=settings_file):
            self.assertIsNone(last_project_file_from_settings())

    @patch("zimbo_gui.sys.frozen", True, create=True)
    def test_packaged_application_root_resolves_above_dist_folder(self):
        executable = self.folder / "dist" / "Zimbo" / "Zimbo.exe"
        with patch("zimbo_gui.sys.executable", str(executable)):
            self.assertEqual(application_root(), self.folder)

    @patch("zimbo_gui.subprocess.run")
    def test_python_runtime_requires_version_311(self, run):
        run.return_value = CompletedProcess([], 0, stdout="3.11\n", stderr="")
        self.assertIsNone(python_runtime_error("python"))

        run.return_value = CompletedProcess([], 0, stdout="3.12\n", stderr="")
        self.assertIn("Python 3.11 is required", python_runtime_error("python"))


if __name__ == "__main__":
    unittest.main()
