import json
import tempfile
import unittest
from subprocess import CompletedProcess
from pathlib import Path
from unittest.mock import patch

from PySide6.QtGui import QColor, QImage
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtMultimedia import QVideoFrame
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from subtitle_editor_io import read_document

from zimbo_gui import (
    ClickableVideoWidget,
    MainWindow,
    WelcomeDialog,
    application_root,
    config_path,
    default_project_settings,
    latest_subtitle,
    latest_versioned_file,
    load_project_settings,
    last_project_file_from_settings,
    model_cache_path,
    next_versioned_output,
    output_path_for_run,
    project_json_filename,
    project_folders,
    project_settings_path,
    python_runtime_error,
    save_project_settings,
)


class WelcomeDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_welcome_keeps_last_project_and_cancel_actions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir) / "project.json"
            project.touch()
            dialog = WelcomeDialog(project)
            self.assertFalse(dialog.windowIcon().pixmap(24, 24).isNull())
            self.assertTrue(dialog.open_last_project_button.isEnabled())
            dialog.open_last_project_button.click()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(dialog.project_file, project.resolve())

            dialog = WelcomeDialog()
            self.assertFalse(dialog.open_last_project_button.isEnabled())
            dialog.cancel_button.click()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)

    def test_theme_toggle_persists_without_losing_other_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps({"ProjectFile": "project.json"}), encoding="utf-8")
            with patch("zimbo_gui.config_path", return_value=path):
                dialog = WelcomeDialog()
                dialog.title_bar.dark_toggle.click()
                self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["DarkMode"])
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["ProjectFile"], "project.json")
                self.assertIn("#242629", dialog.styleSheet())
                dialog.title_bar.dark_toggle.click()
                self.assertFalse(json.loads(path.read_text(encoding="utf-8"))["DarkMode"])
                dialog.close()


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
        load_settings = patch.object(MainWindow, "_load_settings", return_value={})
        save_settings = patch.object(MainWindow, "_save_settings", return_value=True)
        load_settings.start()
        save_settings.start()
        self.addCleanup(load_settings.stop)
        self.addCleanup(save_settings.stop)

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
                "ResumeExisting": True,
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
        self.assertTrue(loaded["ResumeExisting"])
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

    def test_resume_uses_latest_existing_subtitle_in_selected_format(self):
        older = self.folder / "Episode_v002.srt"
        latest = self.folder / "Episode_v010.srt"
        other_format = self.folder / "Episode_v020.ass"
        older.touch()
        latest.touch()
        other_format.touch()

        self.assertEqual(
            output_path_for_run(
                self.folder, "Episode", "srt", resume=True
            ),
            latest,
        )

    def test_resume_falls_back_to_legacy_unversioned_subtitle(self):
        legacy = self.folder / "Episode.srt"
        legacy.touch()

        self.assertEqual(
            output_path_for_run(
                self.folder, "Episode", "srt", resume=True
            ),
            legacy,
        )

    def test_resume_creates_a_new_output_when_missing_and_conflicts_with_new_version(self):
        self.assertEqual(
            output_path_for_run(self.folder, "Episode", "srt", resume=True),
            self.folder / "Episode_v001.srt",
        )
        with self.assertRaisesRegex(ValueError, "cannot both be selected"):
            output_path_for_run(
                self.folder,
                "Episode",
                "srt",
                resume=True,
                new_version=True,
            )

    def test_batch_plans_per_video_choices_and_saves_always_yes(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        paths = [videos / f"Episode{i}.mp4" for i in range(1, 5)]
        for path in paths:
            path.touch()
        for path in paths[:3]:
            (subtitles / f"{path.stem}_v001.srt").write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n",
                encoding="utf-8",
            )
        window = MainWindow(project_override=self.folder)
        window.output_format.setCurrentText("srt")
        window.resume_existing.setChecked(False)
        window.new_version.setChecked(False)
        with patch.object(
            window,
            "_ask_resume_existing",
            side_effect=[
                QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.YesToAll,
            ],
        ) as prompt:
            resume_names = window._plan_batch_outputs(paths, "srt")

        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(resume_names, [path.name for path in paths[1:]])
        self.assertEqual(window.run_output_paths[paths[0].name].name, "Episode1_v002.srt")
        self.assertEqual(window.run_output_paths[paths[1].name].name, "Episode2_v001.srt")
        self.assertEqual(window.run_output_paths[paths[3].name].name, "Episode4_v001.srt")
        self.assertTrue(load_project_settings(window._project_file())["ResumeExisting"])
        window.close()
        app.processEvents()

    def test_batch_cancel_does_not_leave_output_plan(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        video = videos / "Episode.mp4"
        video.touch()
        (subtitles / "Episode_v001.srt").touch()
        window = MainWindow(project_override=self.folder)
        window.resume_existing.setChecked(False)
        window.new_version.setChecked(False)
        with patch.object(
            window, "_ask_resume_existing", return_value=QMessageBox.StandardButton.Cancel
        ):
            self.assertIsNone(window._plan_batch_outputs([video], "srt"))
        self.assertEqual(window.run_output_paths, {})
        window.close()
        app.processEvents()

    def test_batch_yes_resumes_only_for_this_run(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        video = videos / "Episode.mp4"
        video.touch()
        (subtitles / "Episode_v001.srt").touch()
        window = MainWindow(project_override=self.folder)
        window.resume_existing.setChecked(False)
        window.new_version.setChecked(False)
        with patch.object(
            window, "_ask_resume_existing", return_value=QMessageBox.StandardButton.Yes
        ):
            self.assertEqual(window._plan_batch_outputs([video], "srt"), [video.name])
        self.assertFalse(window.resume_existing.isChecked())
        self.assertEqual(window.run_output_paths[video.name].name, "Episode_v001.srt")
        window.close()
        app.processEvents()

    def test_fixed_edits_and_deletions_are_staged_until_explicit_save(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n",
            encoding="utf-8",
        )
        fixed = subtitles / "Episode_v001_my.srt"
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        self.assertFalse(fixed.exists())
        self.assertEqual(window.fixed_grid.rowCount(), 2)
        window.fixed_grid.setCurrentCell(0, 0)
        window.fixed_caption_editor.setPlainText("Corrected")
        QTest.mouseClick(
            window.fixed_grid.viewport(), Qt.MouseButton.LeftButton,
            pos=window.fixed_grid.visualItemRect(window.fixed_grid.item(1, 0)).center(),
        )
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✕"))
        generated.write_text(
            generated.read_text(encoding="utf-8")
            + "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )
        window.update_editor()
        self.assertFalse(fixed.exists())
        self.assertEqual(window.fixed_grid.item(0, 3).text(), "Corrected")
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "[Deleted]")
        self.assertEqual(window.fixed_grid.item(2, 3).text(), "Three")
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual(
            [entry["text"] for entry in read_document(fixed)["entries"]],
            ["Corrected", "Three"],
        )
        window.reload_fixed()
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✕"))
        window._fixed_cell_clicked(1, 0)
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✓"))
        self.assertEqual(len(read_document(fixed)["entries"]), 2)
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual(
            [entry["text"] for entry in read_document(fixed)["entries"]],
            ["Corrected", "Two", "Three"],
        )
        window.close()
        app.processEvents()

    def test_existing_fixed_file_is_unchanged_until_save_and_conflicts_are_protected(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n",
            encoding="utf-8",
        )
        fixed = subtitles / "Episode_v001_my.srt"
        fixed.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nManual\n\n",
            encoding="utf-8",
        )
        original = fixed.read_bytes()
        window = MainWindow(project_override=self.folder)
        window.fixed_grid.setCurrentCell(0, 0)
        window.fixed_caption_editor.setPlainText("Staged")
        generated.write_text(
            generated.read_text(encoding="utf-8")
            + "2\n00:00:03,000 --> 00:00:04,000\nNew cue\n\n",
            encoding="utf-8",
        )
        window.update_editor()
        self.assertEqual(fixed.read_bytes(), original)
        self.assertEqual(window.fixed_grid.item(0, 3).text(), "Staged")
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "New cue")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Cancel):
            window.reload_fixed()
        self.assertEqual(window.fixed_grid.item(0, 3).text(), "Staged")
        fixed.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nExternal\n\n",
            encoding="utf-8",
        )
        with patch("zimbo_gui.QMessageBox.warning", return_value=QMessageBox.No):
            self.assertFalse(window.save_fixed(show_errors=True))
        self.assertEqual(read_document(fixed)["entries"][0]["text"], "External")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
            window.close()
        app.processEvents()

    def test_multiple_selection_disables_caption_editor(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        (subtitles / "Episode_v001.srt").write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n", encoding="utf-8"
        )
        window = MainWindow(project_override=self.folder)
        grid = window.fixed_grid
        grid.setCurrentCell(0, 0)
        self.assertTrue(window.fixed_caption_editor.isEnabled())
        grid.selectionModel().select(
            grid.model().index(1, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.assertFalse(window.fixed_caption_editor.isEnabled())
        self.assertFalse(window.fixed_caption_label.isEnabled())
        grid.selectRow(0)
        self.assertTrue(window.fixed_caption_editor.isEnabled())
        window.close()
        app.processEvents()

    def test_previous_fixed_is_renamed_without_overwriting_my(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        for name in ("First", "Second"):
            (videos / f"{name}.mp4").touch()
            content = "1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n"
            (subtitles / f"{name}_v001.srt").write_text(content, encoding="utf-8")
            (subtitles / f"{name}_v001_fixed.srt").write_text(content.replace("Original", "Old"), encoding="utf-8")
        current = subtitles / "Second_v001_my.srt"
        current.write_text(content.replace("Original", "Current"), encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        self.assertFalse((subtitles / "First_v001_fixed.srt").exists())
        self.assertEqual(read_document(subtitles / "First_v001_my.srt")["entries"][0]["text"], "Old")
        window.video_table.setCurrentCell(1, 0)
        self.assertTrue((subtitles / "Second_v001_fixed.srt").exists())
        self.assertEqual(read_document(current)["entries"][0]["text"], "Current")
        self.assertEqual(window.fixed_grid.item(0, 3).text(), "Current")
        window.close()
        app.processEvents()

    def test_cancel_switch_keeps_unsaved_editor_and_selection(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        for name in ("First", "Second"):
            (videos / f"{name}.mp4").touch()
            (subtitles / f"{name}_v001.srt").write_text(
                f"1\n00:00:01,000 --> 00:00:02,000\n{name}\n\n",
                encoding="utf-8",
            )
        window = MainWindow(project_override=self.folder)
        window.fixed_grid.setCurrentCell(0, 0)
        window.fixed_caption_editor.setPlainText("Unsaved")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Cancel):
            window.video_table.setCurrentCell(1, 0)
        self.assertEqual(window._selected_video_path().name, "First.mp4")
        self.assertEqual(window.fixed_grid.item(0, 3).text(), "Unsaved")
        self.assertTrue(window.fixed_dirty)
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
            window.close()
        app.processEvents()

    def test_deleted_cue_follows_timing_when_generated_rows_shift(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        window._fixed_cell_clicked(1, 0)
        generated.write_text(
            "1\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            "2\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )
        window.update_editor()
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✕"))
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "Three")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
            window.close()
        app.processEvents()

    def test_application_root_is_source_folder_when_not_packaged(self):
        self.assertEqual(application_root(), Path(__file__).resolve().parent)
        root = Path(__file__).resolve().parent
        self.assertEqual(
            config_path(),
            root / ".user-data" / "config.json",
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
        executable = self.folder / "build" / "Zimbo" / "Zimbo.exe"
        (self.folder / "bin").mkdir()
        with patch("zimbo_gui.sys.executable", str(executable)):
            self.assertEqual(application_root(), self.folder)
            self.assertEqual(
                config_path(),
                self.folder / "bin" / ".user-data" / "config.json",
            )
            self.assertEqual(model_cache_path(), self.folder / "bin" / "models")

    @patch("zimbo_gui.subprocess.run")
    def test_python_runtime_requires_version_311(self, run):
        run.return_value = CompletedProcess([], 0, stdout="3.11\n", stderr="")
        self.assertIsNone(python_runtime_error("python"))

        run.return_value = CompletedProcess([], 0, stdout="3.12\n", stderr="")
        self.assertIn("Python 3.11 is required", python_runtime_error("python"))


if __name__ == "__main__":
    unittest.main()
