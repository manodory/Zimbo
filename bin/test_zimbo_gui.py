import hashlib
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from subprocess import CompletedProcess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtCore import QByteArray, QEvent, QItemSelectionModel, QPoint, QProcess, QProcessEnvironment, Qt
from PySide6.QtMultimedia import QMediaPlayer, QVideoFrame
from PySide6.QtNetwork import QNetworkReply
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QHeaderView, QMessageBox, QStyleOptionProgressBar, QToolButton, QWidget

from subtitle_editor_io import OCR_REVIEW_MARKER, read_ass_style, read_document

from zimbo_gui import (
    ClickableVideoWidget,
    MainWindow,
    SubtitleStyleDialog,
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
    welcome_dark_mode,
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

    def test_saved_theme_renders_on_startup_and_when_toggled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps({"DarkMode": True}), encoding="utf-8")
            with patch("zimbo_gui.config_path", return_value=path):
                dialog = WelcomeDialog(None, welcome_dark_mode())
                dialog.show()
                self.app.processEvents()
                content = dialog.findChild(QWidget, "welcomeContent")
                self.assertTrue(dialog.title_bar.dark_toggle.isChecked())
                self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#242629"))

                dialog.title_bar.dark_toggle.click()
                self.app.processEvents()
                self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#f3f3f3"))
                self.assertFalse(welcome_dark_mode())
                dialog.title_bar.dark_toggle.click()
                self.app.processEvents()
                self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#242629"))
                self.assertTrue(welcome_dark_mode())
                dialog.close()

    def test_action_buttons_keep_dark_background_when_default_or_focused(self):
        dialog = WelcomeDialog(None, True)
        try:
            dialog.show()
            self.app.processEvents()
            new_button = dialog.new_project_button
            open_button = dialog.open_project_button

            def background(button):
                image = button.grab().toImage()
                return image.pixelColor(15, image.height() // 2)

            new_button.setDefault(True)
            self.app.processEvents()
            self.assertTrue(new_button.isDefault())
            self.assertEqual(background(new_button), background(open_button))
            open_button.setFocus()
            self.app.processEvents()
            self.assertTrue(open_button.hasFocus())
            self.assertEqual(background(open_button), background(new_button))
        finally:
            dialog.close()

    def test_welcome_does_not_preselect_a_project_action(self):
        for dark in (False, True):
            with self.subTest(dark=dark), \
                    patch.object(WelcomeDialog, "choose_new_project") as create_project, \
                    patch.object(WelcomeDialog, "choose_existing_project") as open_project:
                dialog = WelcomeDialog(None, dark)
                try:
                    dialog.show()
                    self.app.processEvents()
                    for button in (dialog.new_project_button, dialog.open_project_button):
                        self.assertFalse(button.isDefault())
                        self.assertFalse(button.hasFocus())
                    QTest.keyClick(dialog, Qt.Key.Key_Return)
                    create_project.assert_not_called()
                    open_project.assert_not_called()
                    dialog.open_project_button.setFocus()
                    QTest.keyClick(dialog.open_project_button, Qt.Key.Key_Return)
                    open_project.assert_called_once()
                finally:
                    dialog.close()

    def test_theme_follows_welcome_and_main_window_changes(self):
        stylesheet = self.app.styleSheet()
        palette = self.app.palette()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps({"ProjectFolder": temp_dir}), encoding="utf-8")
            with patch("zimbo_gui.config_path", return_value=path), \
                    patch("zimbo_gui.load_openai_key", return_value=None):
                welcome = WelcomeDialog(None, welcome_dark_mode())
                welcome.title_bar.dark_toggle.click()
                welcome.close()
                window = MainWindow()
                try:
                    self.assertTrue(window.title_bar.dark_toggle.isChecked())
                    window.set_dark_mode(False)
                    self.assertFalse(welcome_dark_mode())
                    window.set_dark_mode(True)
                    window.close()
                    welcome = WelcomeDialog(None, welcome_dark_mode())
                    welcome.show()
                    self.app.processEvents()
                    content = welcome.findChild(QWidget, "welcomeContent")
                    self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#242629"))
                    welcome.title_bar.dark_toggle.click()
                    self.app.processEvents()
                    self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#f3f3f3"))
                    welcome.close()
                    welcome = WelcomeDialog(None, welcome_dark_mode())
                    welcome.show()
                    self.app.processEvents()
                    content = welcome.findChild(QWidget, "welcomeContent")
                    self.assertFalse(welcome.title_bar.dark_toggle.isChecked())
                    self.assertEqual(content.grab().toImage().pixelColor(10, 10), QColor("#f3f3f3"))
                    welcome.close()
                    window = MainWindow()
                    self.assertFalse(window.title_bar.dark_toggle.isChecked())
                finally:
                    window.close()
                    self.app.setStyleSheet(stylesheet)
                    self.app.setPalette(palette)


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

    def test_style_dialog_and_video_preview_use_ass_settings(self):
        style = {
            "fontname": "Arial", "fontsize": 24.0, "primarycolour": "#FF0000",
            "outlinecolour": "#000000", "bold": False, "italic": True,
            "alignment": 7, "marginl": 10, "marginr": 10, "marginv": 10,
        }
        dialog = SubtitleStyleDialog(style)
        self.assertEqual(dialog.style_values(), style)
        widget = ClickableVideoWidget()
        widget.resize(384, 288)
        widget.set_subtitle_style(dialog.style_values())
        widget.set_subtitle("Caption")
        widget.show()
        self.app.processEvents()
        image = widget.grab().toImage()
        self.assertTrue(any(
            image.pixelColor(x, y).red() > 150 and image.pixelColor(x, y).green() < 80
            for y in range(10, 60) for x in range(10, 130)
        ))
        widget.close()
        dialog.close()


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

    def test_used_ollama_model_is_unloaded_when_batch_stops(self):
        self._check_ollama_unload("stop")

    def test_used_ollama_model_is_unloaded_when_batch_finishes(self):
        self._check_ollama_unload("finish")

    def test_used_ollama_model_is_unloaded_when_window_closes(self):
        self._check_ollama_unload("close")

    def _check_ollama_unload(self, mode):
        requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                requests.append((self.path, json.loads(self.rfile.read(length))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"done":true,"done_reason":"unload"}')

            def log_message(self, *_args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        process = QProcess(window)
        window._ollama_run = (f"http://127.0.0.1:{server.server_port}", "test-model")
        window._ollama_marker_dir = tempfile.TemporaryDirectory(prefix="zimbo-test-ollama-")
        marker = Path(window._ollama_marker_dir.name) / "used"
        window.batch_process = process
        process.setProgram(sys.executable)
        script = "import os; open(os.environ['ZIMBO_OLLAMA_USAGE_MARKER'], 'w').close()"
        if mode != "finish":
            script += "; input()"
        process.setArguments(["-u", "-c", script])
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("ZIMBO_OLLAMA_USAGE_MARKER", str(marker))
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(lambda: window._read_process_output(process))
        process.readyReadStandardError.connect(lambda: window._read_process_output(process, True))
        process.finished.connect(window._batch_finished)
        window._set_running(True)
        try:
            process.start()
            self.assertTrue(process.waitForStarted(5000))
            if mode != "finish":
                for _ in range(250):
                    app.processEvents()
                    if marker.is_file():
                        break
                    QTest.qWait(20)
                self.assertTrue(marker.is_file())
                self.assertEqual(requests, [])
                if mode == "stop":
                    window.stop_batch()
                else:
                    with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
                        window.close()
            for _ in range(250):
                app.processEvents()
                if requests and window._ollama_reply is None:
                    break
                QTest.qWait(20)
            app.processEvents()
            self.assertEqual(requests, [("/api/generate", {"model": "test-model", "keep_alive": 0})])
            self.assertIn("unloaded", window.log.toPlainText().lower())
            if mode == "close":
                self.assertFalse(window.isVisible())
        finally:
            if process.state() != QProcess.NotRunning:
                process.kill()
                process.waitForFinished(5000)
            window.batch_process = None
            window.close()
            app.processEvents()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_batch_without_ollama_use_does_not_unload_a_model(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        try:
            window.batch_process = QProcess(window)
            window._ollama_run = ("http://127.0.0.1:11434", "other-model")
            window._ollama_marker_dir = tempfile.TemporaryDirectory(prefix="zimbo-test-ollama-")
            marker_dir = Path(window._ollama_marker_dir.name)
            with patch.object(window._ollama_network, "post") as post:
                window._batch_finished(0, None)
            post.assert_not_called()
            self.assertIsNone(window._ollama_reply)
            self.assertFalse(marker_dir.exists())
        finally:
            window.close()
            app.processEvents()

    def test_model_unload_failure_is_reported(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        try:
            window._model_unload_finished("Done.", "Server unavailable")
            self.assertIn("Server unavailable", window.log.toPlainText())
            self.assertIn("Model unload failed", window.progress.toolTip())
        finally:
            window.close()
            app.processEvents()

    def test_unconfirmed_model_unload_is_reported(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        try:
            reply = SimpleNamespace(
                error=lambda: QNetworkReply.NoError,
                readAll=lambda: QByteArray(b'{"done":true}'),
                deleteLater=lambda: None,
            )
            window._handle_model_unload(reply, "Done.")
            self.assertIn("did not confirm", window.log.toPlainText())
            self.assertIn("Model unload failed", window.progress.toolTip())
        finally:
            window.close()
            app.processEvents()

    def test_new_project_creates_folders_and_moves_only_root_videos_with_unique_names(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        videos.mkdir()
        (videos / "Episode.mp4").write_bytes(b"existing")
        (videos / "Episode (1).mp4").write_bytes(b"existing numbered")
        (self.folder / "Episode.mp4").write_bytes(b"new")
        (self.folder / "note.txt").write_text("keep", encoding="utf-8")
        nested = self.folder / "nested"
        nested.mkdir()
        (nested / "Nested.mkv").write_bytes(b"nested")
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes) as question, \
                    patch("zimbo_gui.QMessageBox.information") as information:
                window.accept_project_settings()
            question.assert_called_once()
            information.assert_called_once()
            for name in ("videos", "subtitles", "crops", "training_data", "logs"):
                self.assertTrue((self.folder / name).is_dir())
            self.assertTrue(project_settings_path(self.folder).is_file())
            self.assertEqual((videos / "Episode.mp4").read_bytes(), b"existing")
            self.assertEqual((videos / "Episode (1).mp4").read_bytes(), b"existing numbered")
            self.assertEqual((videos / "Episode (2).mp4").read_bytes(), b"new")
            self.assertTrue((nested / "Nested.mkv").exists())
            self.assertTrue((self.folder / "note.txt").exists())
            self.assertEqual(window.video_table.rowCount(), 3)
            self.assertEqual(window.title_bar.project_title.text(), self.folder.name)
            self.assertIn(self.folder.name, window.windowTitle())
        finally:
            window.close()
            app.processEvents()

    def test_new_project_can_decline_video_move(self):
        app = QApplication.instance() or QApplication([])
        (self.folder / "Episode.mp4").write_bytes(b"video")
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.No):
                window.accept_project_settings()
            self.assertTrue((self.folder / "Episode.mp4").exists())
            self.assertTrue((self.folder / "videos").is_dir())
            with patch("zimbo_gui.QMessageBox.question") as question:
                window.accept_project_settings()
            question.assert_not_called()
        finally:
            window.close()
            app.processEvents()

    def test_new_project_reports_folder_creation_failure_without_saving(self):
        app = QApplication.instance() or QApplication([])
        (self.folder / "videos").write_text("not a folder", encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QMessageBox.critical") as error, \
                    patch("zimbo_gui.QMessageBox.question") as question:
                window.accept_project_settings()
            error.assert_called_once()
            question.assert_not_called()
            self.assertFalse(project_settings_path(self.folder).exists())
        finally:
            window.close()
            app.processEvents()

    def test_video_move_failure_reports_error_and_keeps_source(self):
        app = QApplication.instance() or QApplication([])
        source = self.folder / "Episode.mp4"
        source.write_bytes(b"video")
        window = MainWindow(project_override=self.folder)
        try:
            failing_file = SimpleNamespace(rename=lambda _destination: False, errorString=lambda: "access denied")
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes), \
                    patch("zimbo_gui.QMessageBox.warning") as warning, \
                    patch("zimbo_gui.QFile", return_value=failing_file):
                window.accept_project_settings()
            warning.assert_called_once()
            self.assertIn("access denied", warning.call_args.args[2])
            self.assertEqual(source.read_bytes(), b"video")
            self.assertFalse((self.folder / "videos" / source.name).exists())
        finally:
            window.close()
            app.processEvents()

    def test_workspace_tabs_controls_and_player_icons(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        try:
            tabs = window.layout_tabs
            menu_titles = [action.text() for action in window.main_menubar.actions()]
            self.assertIn("File", menu_titles)
            self.assertNotIn("Layout", menu_titles)
            self.assertEqual([tabs.tabText(i) for i in range(tabs.count())],
                             ["Edit", "OCR", "Transcribe", "Translate"])
            for index in (0, 2, 3):
                with patch("zimbo_gui.QMessageBox.information") as message:
                    tabs.setCurrentIndex(index)
                message.assert_called_once()
                self.assertEqual(tabs.currentIndex(), 1)
            self.assertEqual(window.copy_generated_button.text(), "Populate ➤")
            self.assertEqual(window.save_fixed_button.text(), "Save")
            self.assertGreater(window.copy_generated_button.x(), window.process_caption_button.x())
            self.assertGreater(window.log_button.x(), window.stop_button.x())
            self.assertLess(window.log_button.x() - window.stop_button.geometry().right(), 30)
            self.assertTrue(window.play_pause_button.text() == "" and not window.play_pause_button.icon().isNull())
            self.assertTrue(window.stop_playback_button.text() == "" and not window.stop_playback_button.icon().isNull())
            window._player_playback_state_changed(QMediaPlayer.PlaybackState.PlayingState)
            self.assertEqual(window.play_pause_button.accessibleName(), "Pause")
            window._player_playback_state_changed(QMediaPlayer.PlaybackState.PausedState)
            self.assertEqual(window.play_pause_button.accessibleName(), "Play")
            center = window.title_bar.project_title.geometry().center().x()
            self.assertLessEqual(abs(center - window.title_bar.width() // 2), 1)
        finally:
            window.close()
            app.processEvents()

    def test_workspace_tabs_render_readable_in_both_themes(self):
        app = QApplication.instance() or QApplication([])
        stylesheet, palette = app.styleSheet(), app.palette()
        window = MainWindow(project_override=self.folder)

        def luminance(color):
            channels = (color.redF(), color.greenF(), color.blueF())
            linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
                      for value in channels]
            return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))

        try:
            window.show()
            for dark, foreground, background, selected in (
                (True, "#e1e4e8", "#292d33", "#3e5e7d"),
                (False, "#25282d", "#f1f3f5", "#cbdff3"),
            ):
                with self.subTest(dark=dark):
                    window._apply_dark_mode(dark)
                    app.processEvents()
                    tabs = window.layout_tabs
                    image = tabs.grab().toImage()
                    for index in range(tabs.count()):
                        rect = tabs.tabRect(index)
                        colors = {
                            image.pixelColor(x, y).name()
                            for y in range(rect.top() + 2, rect.bottom() - 1)
                            for x in range(rect.left() + 2, rect.right() - 1)
                        }
                        self.assertIn(foreground, colors, tabs.tabText(index))
                        tab_background = selected if index == tabs.currentIndex() else background
                        self.assertIn(tab_background, colors, tabs.tabText(index))
                        light, dark_value = sorted(
                            (luminance(QColor(foreground)), luminance(QColor(tab_background))),
                            reverse=True,
                        )
                        self.assertGreaterEqual((light + 0.05) / (dark_value + 0.05), 4.5)
        finally:
            window.close()
            app.setStyleSheet(stylesheet)
            app.setPalette(palette)
            app.processEvents()

    def test_workspace_tabs_center_on_menu_row_when_resized(self):
        app = QApplication.instance() or QApplication([])
        stylesheet, palette = app.styleSheet(), app.palette()
        window = MainWindow(project_override=self.folder)
        try:
            window.show()
            for dark in (False, True):
                window._apply_dark_mode(dark)
                for width in (1024, 1400, 1800):
                    with self.subTest(dark=dark, width=width):
                        window.resize(width, 800)
                        app.processEvents()
                        tabs = window.layout_tabs
                        center = tabs.mapTo(window, tabs.rect().center()).x()
                        self.assertLessEqual(abs(center - window.rect().center().x()), 2)
                        menu = window.main_menubar
                        last_menu = menu.actions()[-1]
                        menu_right = menu.mapTo(window, menu.rect().topRight()).x()
                        tabs_left = tabs.mapTo(window, tabs.rect().topLeft()).x()
                        self.assertLess(menu_right, tabs_left)
                        if menu.actionGeometry(last_menu).right() > menu.rect().right():
                            overflow = menu.findChild(QToolButton, "qt_menubar_ext_button")
                            self.assertTrue(overflow.isVisible())
                            self.assertIn(last_menu, overflow.menu().actions())
            with patch("zimbo_gui.QMessageBox.information") as message:
                QTest.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(0).center())
            message.assert_called_once()
            self.assertEqual(tabs.currentIndex(), 1)
        finally:
            window.close()
            app.setStyleSheet(stylesheet)
            app.setPalette(palette)
            app.processEvents()

    def test_live_population_rtl_all_and_uncertain_color(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        fixed = subtitles / "Episode_v001_my.srt"
        generated.write_text("1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n", encoding="utf-8")
        fixed.write_text("1\n00:00:01,000 --> 00:00:02,000\nPersonal\n\n", encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        try:
            generated.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n"
                f"2\n00:00:03,000 --> 00:00:04,000\n{OCR_REVIEW_MARKER}\n\n",
                encoding="utf-8",
            )
            window.update_editor()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Personal")
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "\u202b" + OCR_REVIEW_MARKER)
            for table in (window.generated_grid, window.fixed_grid):
                self.assertEqual(table.item(1, 3).foreground().color(), QColor("#df5353"))
            window._toggle_fixed_cue(1)
            window.rtl_all_button.click()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "\u202bPersonal")
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "[Deleted]")
            window._toggle_fixed_cue(1)
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "\u202b" + OCR_REVIEW_MARKER)
            window.rtl_all_button.click()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "\u202bPersonal")
            self.assertTrue(window.save_fixed(show_errors=False))
            self.assertEqual(window.fixed_status_label.text(), "Saved.")
            self.assertEqual([entry["text"] for entry in read_document(fixed)["entries"]],
                             ["\u202bPersonal", "\u202b" + OCR_REVIEW_MARKER])
            window.fixed_grid.item(1, 3).setText("Corrected")
            self.assertNotEqual(window.fixed_grid.item(1, 3).foreground().color(), QColor("#df5353"))
            self.assertEqual(window.fixed_status_label.text(), "Unsaved changes.")
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_workspace_panels_can_float_pin_hide_and_reopen(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        for name in ("OCR Controls", "Video Player", "Generated Subtitle", "My Subtitle"):
            self.assertTrue(window.workspace_docks[name].isVisible(), name)
        self.assertFalse(window.log_dock.isVisible())
        dock = window.workspace_docks["My Subtitle"]
        dock.pin_button.click()
        app.processEvents()
        self.assertTrue(dock.isFloating())
        self.assertEqual(dock.pin_button.accessibleName(), "Pin into workspace")
        self.assertFalse(dock.pin_button.icon().isNull())
        self.assertFalse(dock.pin_button.text())
        dock.pin_button.click()
        app.processEvents()
        self.assertFalse(dock.isFloating())
        QTest.mouseDClick(dock.titleBarWidget(), Qt.LeftButton, pos=QPoint(10, 10))
        app.processEvents()
        self.assertTrue(dock.isFloating())
        dock.pin_button.click()
        app.processEvents()
        dock.close()
        app.processEvents()
        action = dock.toggleViewAction()
        self.assertFalse(action.isChecked())
        action.trigger()
        app.processEvents()
        self.assertTrue(dock.isVisible())
        self.assertTrue(action.isChecked())
        window.close()
        app.processEvents()

    def test_workspace_separators_are_visible_and_draggable_in_both_themes(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        try:
            for dock in window.workspace_docks.values():
                for button in (dock.pin_button, dock.close_button):
                    self.assertLess(button.width(), 28)
                    self.assertLess(button.height(), 28)

            for dark in (False, True):
                window._apply_dark_mode(dark)
                app.processEvents()
                controls = window.workspace_docks["OCR Controls"].geometry()
                player = window.workspace_docks["Video Player"].geometry()
                generated = window.workspace_docks["Generated Subtitle"].geometry()
                personal = window.workspace_docks["My Subtitle"].geometry()
                self.assertEqual(personal.left() - generated.right() - 1, 2)
                points = [
                    (QPoint((controls.right() + player.left()) // 2, controls.center().y()),
                     QPoint(controls.right() - 1, controls.center().y())),
                    (QPoint(player.center().x(), (player.bottom() + generated.top()) // 2),
                     QPoint(player.center().x(), player.bottom() - 1)),
                    (QPoint((generated.right() + personal.left()) // 2, generated.center().y()),
                     QPoint(generated.right() - 1, generated.center().y())),
                ]
                image = window.workspace.grab().toImage()
                for separator, adjacent in points:
                    line = image.pixelColor(separator)
                    background = image.pixelColor(adjacent)
                    contrast = sum(abs(getattr(line, component)() - getattr(background, component)())
                                   for component in ("red", "green", "blue"))
                    self.assertGreater(contrast, 60)

            start = points[-1][0]
            finish = start + QPoint(40, 0)
            before = window.workspace_docks["Generated Subtitle"].width()
            for event_type, pos, button, buttons in (
                (QEvent.Type.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton),
                (QEvent.Type.MouseMove, finish, Qt.NoButton, Qt.LeftButton),
                (QEvent.Type.MouseButtonRelease, finish, Qt.LeftButton, Qt.NoButton),
            ):
                event = QMouseEvent(event_type, pos, window.workspace.mapToGlobal(pos),
                                    button, buttons, Qt.NoModifier)
                QApplication.sendEvent(window.workspace, event)
                app.processEvents()
            self.assertGreater(window.workspace_docks["Generated Subtitle"].width(), before)
        finally:
            window._apply_dark_mode(False)
            window.close()
            app.processEvents()

    def test_subtitle_grids_align_and_columns_scroll_when_resized(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.show()
        try:
            for width, height in ((1600, 900), (1100, 700), (1900, 1100)):
                window.resize(width, height)
                for _ in range(5):
                    app.processEvents()
                generated, fixed = window.generated_grid, window.fixed_grid
                generated_top = generated.mapTo(window, QPoint(0, 0)).y()
                fixed_top = fixed.mapTo(window, QPoint(0, 0)).y()
                self.assertEqual(generated_top, fixed_top)
                self.assertEqual(generated_top + generated.height(), fixed_top + fixed.height())
                self.assertEqual(
                    generated.viewport().mapTo(window, QPoint(0, 0)).y() + generated.viewport().height(),
                    fixed.viewport().mapTo(window, QPoint(0, 0)).y() + fixed.viewport().height(),
                )
                if (width, height) == (1100, 700):
                    generated_scroll, fixed_scroll = window.subtitle_scroll_areas
                    generated_bar = generated_scroll.verticalScrollBar()
                    fixed_bar = fixed_scroll.verticalScrollBar()
                    self.assertGreater(generated_bar.maximum(), 0)
                    generated_bar.setValue(generated_bar.maximum())
                    self.assertEqual(generated_bar.value(), fixed_bar.value())
                    generated_bar.setValue(0)
            for table in (window.generated_grid, window.fixed_grid):
                header = table.horizontalHeader()
                for column in range(table.columnCount()):
                    self.assertEqual(header.sectionResizeMode(column), QHeaderView.Interactive)
                header.resizeSection(3, 1100)
                self.assertEqual(table.columnWidth(3), 1100)
            for _ in range(5):
                app.processEvents()
            self.assertGreater(window.generated_grid.horizontalScrollBar().maximum(), 0)
            self.assertGreater(window.fixed_grid.horizontalScrollBar().maximum(), 0)
            self.assertTrue(window.generated_grid.horizontalScrollBar().isVisible())
            self.assertTrue(window.fixed_grid.horizontalScrollBar().isVisible())
            window.generated_grid.horizontalScrollBar().setValue(
                window.generated_grid.horizontalScrollBar().maximum()
            )
            self.assertGreater(window.generated_grid.horizontalScrollBar().value(), 0)
            entries = [
                {"start": "00:00:01,000", "end": "00:00:02,000",
                 "text": "A long caption that wraps when the caption column is narrow."}
            ]
            window._set_entries(window.generated_grid, entries)
            window._set_entries(window.fixed_grid, entries)
            window.generated_grid.horizontalHeader().resizeSection(3, 80)
            app.processEvents()
            self.assertEqual(window.generated_grid.rowHeight(0), window.fixed_grid.rowHeight(0))
            self.assertGreater(window.generated_grid.rowHeight(0), 30)
            for column in range(window.video_table.columnCount()):
                self.assertEqual(window.video_table.horizontalHeader().sectionResizeMode(column),
                                 QHeaderView.Interactive)
            window.video_table.horizontalHeader().resizeSection(0, 900)
            app.processEvents()
            self.assertGreater(window.video_table.horizontalScrollBar().maximum(), 0)
            for table in (window.generated_grid, window.fixed_grid):
                for column in range(table.columnCount()):
                    table.horizontalHeader().resizeSection(column, 40)
            for _ in range(5):
                app.processEvents()
            self.assertFalse(window.generated_grid.horizontalScrollBar().isVisible())
            self.assertFalse(window.fixed_grid.horizontalScrollBar().isVisible())
            window.generated_grid.horizontalHeader().resizeSection(3, 1100)
            for _ in range(5):
                app.processEvents()
            self.assertTrue(window.generated_grid.horizontalScrollBar().isVisible())
            self.assertTrue(window.fixed_grid.horizontalScrollBar().isVisible())
        finally:
            window.close()
            app.processEvents()

    def test_log_window_keeps_output_when_closed_and_reopened(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        window._append_log("before opening\n")
        self.assertFalse(window.log_dock.isVisible())
        window.log_button.click()
        app.processEvents()
        self.assertTrue(window.log_dock.isVisible())
        self.assertFalse(window.log_dock.isFloating())
        self.assertIn("before opening", window.log.toPlainText())
        window.log_dock.close()
        window._append_log("while hidden\n")
        window.log_dock.toggleViewAction().trigger()
        app.processEvents()
        self.assertIn("while hidden", window.log.toPlainText())
        window.clear_log_button.click()
        self.assertEqual(window.log.toPlainText(), "")
        window.close()
        app.processEvents()

    def test_log_is_pinned_during_actions_and_closes_when_idle(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        try:
            window.log_dock.setFloating(True)
            window.batch_process = SimpleNamespace(errorString=lambda: "start failed")
            window._set_running(True)
            app.processEvents()
            self.assertTrue(window.log_dock.isVisible())
            self.assertFalse(window.log_dock.isFloating())
            window.aux_process = SimpleNamespace()
            with patch.object(window, "_read_process_output"), patch.object(window, "refresh_videos"):
                window._batch_finished(0, None)
            self.assertTrue(window.log_dock.isVisible())
            window.aux_process = None
            window._hide_action_log_if_idle()
            self.assertFalse(window.log_dock.isVisible())

            window.batch_process = SimpleNamespace(errorString=lambda: "start failed")
            window._set_running(True)
            with patch("zimbo_gui.QMessageBox.critical"):
                window._process_error(QProcess.FailedToStart)
            self.assertIsNone(window.batch_process)
            self.assertFalse(window.log_dock.isVisible())

            window._start_aux_process(
                sys.executable, ["-c", "import time; print('running', flush=True); time.sleep(0.5)"],
                "Test action",
            )
            process = window.aux_process
            self.assertTrue(process.waitForStarted(5000))
            self.assertTrue(window.log_dock.isVisible())
            self.assertFalse(window.log_dock.isFloating())
            self.assertTrue(process.waitForFinished(10000))
            app.processEvents()
            self.assertIsNone(window.aux_process)
            self.assertFalse(window.log_dock.isVisible())
            window.log_button.click()
            self.assertTrue(window.log_dock.isVisible())
            self.assertIn("Test action finished", window.log.toPlainText())
        finally:
            window.close()
            app.processEvents()

    def test_workspace_layout_switching_and_failed_restore(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        self.assertEqual(window.active_layout, "OCR")
        window.register_workspace_layout("Other", window.workspace.saveState())
        window.workspace_docks["My Subtitle"].close()
        window.activate_workspace_layout("Other")
        self.assertTrue(window.workspace_docks["My Subtitle"].isVisible())
        window.activate_workspace_layout("OCR")
        self.assertFalse(window.workspace_docks["My Subtitle"].isVisible())
        window.register_workspace_layout("Invalid", QByteArray(b"invalid"))
        with patch("zimbo_gui.QMessageBox.warning") as warning:
            window.activate_workspace_layout("Invalid")
        warning.assert_called_once()
        self.assertEqual(window.active_layout, "OCR")
        window.close()
        app.processEvents()

    def test_import_srt_stages_ass_and_export_uses_saved_file(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n", encoding="utf-8"
        )
        previous = subtitles / "Episode_v001_my.srt"
        previous.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nPreviously saved\n\n", encoding="utf-8"
        )
        imported = self.folder / "import.srt"
        imported.write_text(
            "1\n00:00:01,001 --> 00:00:02,002\nImported\n\n"
            "2\n00:00:05,000 --> 00:00:06,000\nExtra\n\n", encoding="utf-8"
        )
        target = subtitles / "Episode_v001_my.ass"
        export = self.folder / "export.srt"
        old_bytes, generated_bytes = previous.read_bytes(), generated.read_bytes()
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(imported), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes) as convert:
                window.import_subtitle_action.trigger()
            convert.assert_called_once()
            self.assertTrue(window.fixed_dirty)
            self.assertEqual(window.current_fixed, target)
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Imported")
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "[Deleted]")
            self.assertEqual(window.fixed_grid.item(2, 3).text(), "Extra")
            self.assertEqual(previous.read_bytes(), old_bytes)
            self.assertFalse(target.exists())
            with patch("zimbo_gui.QFileDialog.getSaveFileName", return_value=(str(export), "")):
                window.export_subtitle_action.trigger()
            self.assertEqual(export.read_bytes(), old_bytes)
            with patch("zimbo_gui.QFileDialog.getSaveFileName", return_value=(str(generated), "")), \
                    patch("zimbo_gui.QMessageBox.critical") as error:
                window.export_my_subtitle()
            error.assert_called_once()
            self.assertEqual(generated.read_bytes(), generated_bytes)
            self.assertTrue(window.save_fixed(show_errors=True))
            self.assertEqual(previous.read_bytes(), old_bytes)
            self.assertEqual(generated.read_bytes(), generated_bytes)
            self.assertEqual([entry["text"] for entry in read_document(target)["entries"]],
                             ["Imported", "Extra"])
            window.reload_fixed()
            self.assertEqual(window.current_fixed, target)
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "[Deleted]")
            window.generated_grid.selectRow(0)
            window.copy_generated_to_fixed()
            self.assertEqual(window.fixed_grid.item(0, 1).text(), "0:00:01.00")
            self.assertTrue(window.save_fixed(show_errors=True))
            generated.write_text(
                generated.read_text(encoding="utf-8")
                + "3\n00:00:07,000 --> 00:00:08,000\nNew\n\n", encoding="utf-8"
            )
            window.update_editor()
            self.assertEqual(window.fixed_grid.item(2, 1).text(), "0:00:07.00")
            window._toggle_fixed_cue(1)
            self.assertEqual(window.fixed_grid.item(1, 1).text(), "0:00:03.00")
            self.assertTrue(window.save_fixed(show_errors=True))
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()
        window = MainWindow(project_override=self.folder)
        try:
            self.assertEqual(window.current_fixed, target)
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "\u202bTwo")
        finally:
            window.close()
            app.processEvents()

    def test_import_ass_preserves_formatting_and_cancel_preserves_edits(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.ass"
        generated.write_text(
            "[Script Info]\n[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Original\n", encoding="utf-8"
        )
        imported = self.folder / "import.ass"
        imported.write_text(
            "[Script Info]\nTitle: Imported\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,{\\i1}Imported{\\i0}\n",
            encoding="utf-8",
        )
        target = subtitles / "Episode_v001_my.ass"
        window = MainWindow(project_override=self.folder)
        try:
            window.fixed_grid.item(0, 3).setText("Unsaved")
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(imported), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Cancel):
                window.import_my_subtitle()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Unsaved")
            self.assertFalse(target.exists())
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(imported), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.import_my_subtitle()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Imported")
            self.assertTrue(window.save_fixed(show_errors=True))
            self.assertIn("Title: Imported", target.read_text(encoding="utf-8"))
            self.assertIn("{\\i1}Imported{\\i0}", target.read_text(encoding="utf-8"))
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_import_rejects_unsafe_conversion_and_preserves_external_changes(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.ass"
        header = "[Script Info]\n[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
        generated.write_text(
            header + "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Original\n", encoding="utf-8"
        )
        target = subtitles / "Episode_v001_my.ass"
        target.write_text(
            header + "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Saved\n", encoding="utf-8"
        )
        invalid = self.folder / "invalid.srt"
        invalid.write_text(
            "1\n00:00:01,001 --> 00:00:01,002\nToo short\n\n", encoding="utf-8"
        )
        imported = self.folder / "import.ass"
        imported.write_text(
            header + "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Imported\n", encoding="utf-8"
        )
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(invalid), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes), \
                    patch("zimbo_gui.QMessageBox.critical") as error:
                window.import_my_subtitle()
            error.assert_called_once()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Saved")
            self.assertFalse(window.fixed_dirty)
            external = header + "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,External\n"
            target.write_text(external, encoding="utf-8")
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(imported), "")):
                window.import_my_subtitle()
            with patch("zimbo_gui.QMessageBox.warning", return_value=QMessageBox.No) as warning:
                self.assertFalse(window.save_fixed(show_errors=True))
            warning.assert_called_once()
            self.assertEqual(target.read_text(encoding="utf-8"), external)
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_import_reports_format_preference_save_failure_and_can_retry(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text("1\n00:00:01,000 --> 00:00:02,000\nOne\n\n", encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(generated), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
                window.import_my_subtitle()
            with patch("zimbo_gui.save_my_subtitle_format", side_effect=OSError("disk full")), \
                    patch("zimbo_gui.QMessageBox.critical") as error:
                self.assertFalse(window.save_fixed(show_errors=True))
            error.assert_called_once()
            self.assertIn("File saved, but", error.call_args.args[2])
            self.assertTrue(window.fixed_dirty)
            self.assertTrue((subtitles / "Episode_v001_my.ass").is_file())
            self.assertTrue(window.save_fixed(show_errors=True))
            self.assertFalse(window.fixed_dirty)
            window.reload_fixed()
            self.assertEqual(window.current_fixed.suffix, ".ass")
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_progress_bar_shows_current_video_and_complete_stage(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        chunks = iter((b"[1/2] Episode %p.mp4\n[4/", b"10] 40.0% | elapsed 4s | ETA 6s\n"))
        process = SimpleNamespace(readAllStandardOutput=lambda: next(chunks))
        window._read_process_output(process)
        self.assertEqual(window.progress.text(), "[1/2] Episode %p.mp4")
        window._read_process_output(process)
        self.assertIn("Episode %p.mp4", window.progress.text())
        self.assertIn("OCR 4/10: 40.0%", window.progress.text())
        option = QStyleOptionProgressBar()
        window.progress.initStyleOption(option)
        self.assertIn("Episode %p.mp4", option.text)
        self.assertEqual(window.progress.maximum(), 2)
        self.assertEqual(window.progress.value(), 1)
        window.batch_process = SimpleNamespace(
            readAllStandardOutput=lambda: b"", readAllStandardError=lambda: b""
        )
        window._batch_finished(0, None)
        self.assertEqual(window.progress.text(), "Done.")
        window.close()
        app.processEvents()

    def test_failed_video_remains_visible_while_batch_continues(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow(project_override=self.folder)
        window._parse_progress("[1/2] Episode 12.mp4\nExtraction failed (exit code 1).\n")
        window._parse_progress("[2/2] Episode 13.mp4\n[4/10] 40.0% | elapsed 4s\n")
        self.assertIn("1 video(s) failed; see Log", window.progress.text())
        self.assertIn("Episode 13.mp4", window.progress.text())
        self.assertEqual(window.failed_batch_videos, ["[1/2] Episode 12.mp4"])
        window.close()
        app.processEvents()

    def test_selecting_a_video_during_a_batch_keeps_it_selected(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        for name in ("First", "Second", "Third"):
            (videos / f"{name}.mp4").touch()
            (subtitles / f"{name}_v001.srt").write_text(
                f"1\n00:00:01,000 --> 00:00:02,000\n{name} caption\n\n", encoding="utf-8"
            )
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        window.batch_process = SimpleNamespace()
        window._set_running(True)
        self.assertTrue(window.video_table.isEnabled())
        self.assertFalse(window.video_table.item(0, 0).flags() & Qt.ItemIsUserCheckable)
        self.assertFalse(window.select_all_button.isEnabled())
        window._parse_progress("[2/3] Second.mp4\n")
        self.assertEqual(window._selected_video_path().name, "Second.mp4")
        first_row = window.video_table.visualItemRect(window.video_table.item(0, 2)).center()
        QTest.mouseClick(window.video_table.viewport(), Qt.LeftButton, pos=first_row)
        self.assertEqual(window._selected_video_path().name, "First.mp4")
        self.assertEqual(window.generated_grid.item(0, 3).text(), "First caption")
        window._parse_progress("[3/3] Third.mp4\n[1/10] 10.0% | elapsed 1s\n")
        self.assertEqual(window._selected_video_path().name, "First.mp4")
        self.assertIn("Third.mp4", window.progress.text())
        window.batch_process = None
        window._set_running(False)
        self.assertTrue(window.video_table.item(0, 0).flags() & Qt.ItemIsUserCheckable)
        self.assertTrue(window.select_all_button.isEnabled())
        window.close()
        app.processEvents()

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

    def test_targeted_buttons_use_selected_video_and_caption_settings(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        for name in ("First", "Second"):
            (videos / f"{name}.mp4").touch()
            (subtitles / f"{name}_v001.srt").write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nCaption\n\n", encoding="utf-8"
            )
        window = MainWindow(project_override=self.folder)
        window.video_table.setCurrentCell(1, 0)
        window.generated_grid.setCurrentCell(0, 0)
        self.assertTrue(window.process_caption_button.isEnabled())
        with patch("zimbo_gui.python_runtime_error", return_value=None), \
                patch("zimbo_gui.shutil.which", return_value="tool"), \
                patch("zimbo_gui.model_cache_path", return_value=self.folder), \
                patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes), \
                patch.object(window.media_player, "position", return_value=3500), \
                patch.object(QProcess, "start"):
            window.run_from_position_button.click()
            args = window.batch_process.arguments()
            self.assertEqual(args[args.index("-VideoNames") + 1], "|Second.mp4|")
            self.assertEqual(args[args.index("-StartAt") + 1], "3.5")
            self.assertEqual(Path(args[args.index("-TargetSubtitle") + 1]).name, "Second_v001.srt")
            self.assertFalse(window.process_caption_button.isEnabled())
            self.assertEqual(
                window.batch_process.processEnvironment().value("ZIMBO_OLLAMA_USAGE_MARKER"),
                str(Path(window._ollama_marker_dir.name) / "used"),
            )
            window.batch_process = None
            window._consume_ollama_usage()
            window._set_running(False)
            window._refresh_selected_caption_views()
            window.process_caption_button.click()
            args = window.batch_process.arguments()
            self.assertEqual(args[args.index("-CueIndex") + 1], "1")
            self.assertEqual(args[args.index("-CueStart") + 1], "1.0")
            self.assertEqual(args[args.index("-CueEnd") + 1], "2.0")
            self.assertIn("-ExpectedHash", args)
            window.batch_process = None
            window._consume_ollama_usage()
            window._set_running(False)
        window.close()
        app.processEvents()

    def test_caption_checkboxes_and_multi_caption_processing(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        (subtitles / "Episode_v001.srt").write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        try:
            grid = window.generated_grid
            grid.clearSelection()
            for row in (0, 2):
                checkbox = grid.cellWidget(row, 4)
                QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(7, checkbox.height() // 2))
                app.processEvents()
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [0, 2])
            self.assertTrue(grid.cellWidget(0, 4).isChecked())
            self.assertTrue(grid.cellWidget(2, 4).isChecked())
            self.assertTrue(window.process_caption_button.isEnabled())
            with patch("zimbo_gui.python_runtime_error", return_value=None), \
                    patch("zimbo_gui.shutil.which", return_value="tool"), \
                    patch("zimbo_gui.model_cache_path", return_value=self.folder), \
                    patch.object(QProcess, "start"):
                window.process_caption_button.click()
                args = window.batch_process.arguments()
                self.assertEqual(json.loads(args[args.index("-CueSelection") + 1]),
                                 [[1, 1.0, 2.0], [3, 5.0, 6.0]])
                self.assertIn("-ExpectedHash", args)
                window.batch_process = None
                window._consume_ollama_usage()
                window._set_running(False)

            grid.clearSelection()
            QTest.mouseClick(grid.viewport(), Qt.LeftButton,
                             pos=grid.visualItemRect(grid.item(0, 3)).center())
            QTest.mouseClick(grid.viewport(), Qt.LeftButton, Qt.ControlModifier,
                             pos=grid.visualItemRect(grid.item(2, 3)).center())
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [0, 2])
            self.assertTrue(grid.cellWidget(0, 4).isChecked())
            self.assertTrue(grid.cellWidget(2, 4).isChecked())

            fixed = window.fixed_grid
            fixed.clearSelection()
            for row in (0, 1):
                checkbox = fixed.cellWidget(row, 4)
                QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(7, checkbox.height() // 2))
                app.processEvents()
            self.assertEqual([index.row() for index in fixed.selectionModel().selectedRows()], [0, 1])
            self.assertFalse(window.fixed_caption_editor.isEnabled())
            self.assertTrue(fixed.item(0, 0).text().startswith("✓"))
            checkbox = fixed.cellWidget(1, 4)
            QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(7, checkbox.height() // 2))
            self.assertEqual([index.row() for index in fixed.selectionModel().selectedRows()], [0])
            self.assertTrue(window.fixed_caption_editor.isEnabled())
        finally:
            window.close()
            app.processEvents()

    def test_select_bad_captions_selects_marked_generated_rows_for_processing(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nGood\n\n"
            f"2\n00:00:03,000 --> 00:00:04,000\n{OCR_REVIEW_MARKER}\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nAnother good caption\n\n"
            f"4\n00:00:07,000 --> 00:00:08,000\n\u202b{OCR_REVIEW_MARKER}\n\n"
            f"5\n00:00:09,000 --> 00:00:10,000\n{OCR_REVIEW_MARKER}\n\n",
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        try:
            grid = window.generated_grid
            button = window.select_bad_captions_button
            self.assertTrue(button.isEnabled())
            self.assertGreater(button.x(), window.process_caption_button.x())
            self.assertLess(button.x(), window.copy_generated_button.x())
            grid.selectRow(0)
            button.click()
            self.assertEqual(sorted(index.row() for index in grid.selectionModel().selectedRows()), [1, 3, 4])
            window._toggle_fixed_cue(3)
            self.assertTrue(window.fixed_grid.item(3, 0).text().startswith("✕"))
            button.click()
            self.assertEqual(sorted(index.row() for index in grid.selectionModel().selectedRows()), [1, 4])
            self.assertEqual([grid.cellWidget(row, 4).isChecked() for row in range(5)],
                             [False, True, False, False, True])
            self.assertTrue(window.process_caption_button.isEnabled())
            with patch("zimbo_gui.python_runtime_error", return_value=None), \
                    patch("zimbo_gui.shutil.which", return_value="tool"), \
                    patch("zimbo_gui.model_cache_path", return_value=self.folder), \
                    patch.object(QProcess, "start"):
                window.process_caption_button.click()
                args = window.batch_process.arguments()
                self.assertEqual(json.loads(args[args.index("-CueSelection") + 1]),
                                 [[2, 3.0, 4.0], [5, 9.0, 10.0]])
                window.batch_process = None
                window._consume_ollama_usage()
                window._set_running(False)

            self.assertTrue(window.save_fixed(show_errors=False))
            window.reload_fixed()
            self.assertTrue(window.fixed_grid.item(3, 0).text().startswith("✕"))
            button.click()
            self.assertEqual(sorted(index.row() for index in grid.selectionModel().selectedRows()), [1, 4])
            window._toggle_fixed_cue(1)
            window._toggle_fixed_cue(4)
            self.assertFalse(button.isEnabled())
            window._toggle_fixed_cue(3)
            self.assertTrue(button.isEnabled())
            button.click()
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [3])

            generated.write_text("1\n00:00:01,000 --> 00:00:02,000\nGood\n\n", encoding="utf-8")
            window.update_editor()
            self.assertFalse(button.isEnabled())
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_select_bad_captions_skips_edited_my_rows(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "".join(
                f"{index}\n00:00:0{index},000 --> 00:00:0{index},500\n{OCR_REVIEW_MARKER}\n\n"
                for index in range(1, 5)
            ),
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        try:
            grid = window.generated_grid
            button = window.select_bad_captions_button
            button.click()
            self.assertEqual(sorted(index.row() for index in grid.selectionModel().selectedRows()), [0, 1, 2, 3])
            window.fixed_grid.selectRow(0)
            window.fixed_caption_editor.setPlainText("Manually corrected")
            window.fixed_grid.item(1, 3).setText(OCR_REVIEW_MARKER + " note")
            window.fixed_grid.item(2, 2).setText("00:00:03,600")
            button.click()
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [3])
            self.assertTrue(window.save_fixed(show_errors=False))
            window.reload_fixed()
            button.click()
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [3])
            window.fixed_grid.selectRow(3)
            window.fixed_caption_editor.setPlainText("Corrected too")
            self.assertFalse(button.isEnabled())
            window.fixed_caption_editor.setPlainText("\u202b" + OCR_REVIEW_MARKER)
            self.assertTrue(button.isEnabled())
            button.click()
            self.assertEqual([index.row() for index in grid.selectionModel().selectedRows()], [3])
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_select_bad_captions_allows_automatic_ass_timing_conversion(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            f"1\n00:00:01,001 --> 00:00:02,002\n{OCR_REVIEW_MARKER}\n\n",
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        try:
            with patch("zimbo_gui.QFileDialog.getOpenFileName", return_value=(str(generated), "")), \
                    patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
                window.import_subtitle_action.trigger()
            self.assertEqual(window.fixed_document["format"], "ass")
            self.assertEqual(window.fixed_grid.item(0, 1).text(), "0:00:01.00")
            self.assertTrue(window.select_bad_captions_button.isEnabled())
            window.select_bad_captions_button.click()
            self.assertEqual([index.row() for index in window.generated_grid.selectionModel().selectedRows()], [0])
            self.assertTrue(window.save_fixed(show_errors=False))
            window.reload_fixed()
            self.assertTrue(window.select_bad_captions_button.isEnabled())
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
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
        self.assertFalse(window.style_fixed_button.isEnabled())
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
        self.assertEqual(window.fixed_grid.item(2, 3).text(), "\u202bThree")
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual(
            [entry["text"] for entry in read_document(fixed)["entries"]],
            ["Corrected", "\u202bThree"],
        )
        window.reload_fixed()
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✕"))
        window._fixed_cell_clicked(1, 0)
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✓"))
        self.assertEqual(len(read_document(fixed)["entries"]), 2)
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual(
            [entry["text"] for entry in read_document(fixed)["entries"]],
            ["Corrected", "\u202bTwo", "\u202bThree"],
        )
        window.close()
        app.processEvents()

    def test_copy_selected_captions_applies_rtl_and_restores_deleted(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nHello \u05e9\u05dc\u05d5\u05dd\nSecond line\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nEnglish only\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nUntouched\n\n"
            "4\n00:00:07,000 --> 00:00:08,000\n\u202b\u05e9\u05dc\u05d5\u05dd\n\n",
            encoding="utf-8",
        )
        original = generated.read_bytes()
        fixed = subtitles / "Episode_v001_my.srt"
        window = MainWindow(project_override=self.folder)
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        try:
            window.language.setCurrentIndex(window.language.findData("en"))
            window.fixed_grid.item(0, 3).setText("Old first")
            window.fixed_grid.item(1, 3).setText("Old second")
            window.fixed_grid.item(0, 1).setText("00:00:00,500")
            window.fixed_grid.item(2, 3).setText("Personal edit")
            window._toggle_fixed_cue(3)
            window.generated_grid.clearSelection()
            for row in (0, 1, 3):
                checkbox = window.generated_grid.cellWidget(row, 4)
                QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(7, checkbox.height() // 2))
            self.assertEqual([i.row() for i in window.generated_grid.selectionModel().selectedRows()], [0, 1, 3])
            self.assertTrue(window.copy_generated_button.isEnabled())
            window.copy_generated_button.click()
            expected = ["\u202bHello \u05e9\u05dc\u05d5\u05dd\n\u202bSecond line", "\u202bEnglish only",
                        "Personal edit", "\u202b\u05e9\u05dc\u05d5\u05dd"]
            self.assertEqual([window.fixed_grid.item(row, 3).text() for row in range(4)], expected)
            self.assertEqual(window.fixed_grid.item(0, 1).text(), "00:00:01,000")
            self.assertTrue(window.fixed_grid.item(3, 0).text().startswith("\u2713"))
            self.assertNotIn(4, window.deleted_cues)
            self.assertTrue(window.fixed_dirty)
            self.assertFalse(fixed.exists())
            self.assertEqual(generated.read_bytes(), original)
            window.copy_generated_button.click()
            self.assertEqual([window.fixed_grid.item(row, 3).text() for row in range(4)], expected)
            self.assertTrue(window.save_fixed(show_errors=False))
            self.assertEqual([entry["text"] for entry in read_document(fixed)["entries"]], expected)
            window.generated_grid.clearSelection()
            self.assertFalse(window.copy_generated_button.isEnabled())
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_copy_hebrew_preserves_ass_inline_formatting_when_saved(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.ass"
        generated.write_text(
            "[Script Info]\n[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,{\\i1}\u05e9\u05dc\u05d5\u05dd{\\i0}\n",
            encoding="utf-8",
        )
        fixed = subtitles / "Episode_v001_my.ass"
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        try:
            window.generated_grid.setCurrentCell(0, 0)
            window.copy_generated_button.click()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "\u202b\u05e9\u05dc\u05d5\u05dd")
            self.assertTrue(window.save_fixed(show_errors=False))
            self.assertIn("\u202b{\\i1}\u05e9\u05dc\u05d5\u05dd{\\i0}", fixed.read_text(encoding="utf-8"))
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_copy_selected_captions_does_not_partially_copy_missing_rows(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        (subtitles / "Episode_v001.srt").write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n",
            encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        try:
            window.fixed_grid.item(0, 3).setText("Personal edit")
            window.fixed_grid.setRowCount(1)
            grid = window.generated_grid
            grid.setCurrentCell(0, 0)
            grid.selectionModel().select(
                grid.model().index(1, 0),
                QItemSelectionModel.Select | QItemSelectionModel.Rows,
            )
            window.copy_generated_button.click()
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Personal edit")
            self.assertIn("caption 2", window.copy_status_label.text())
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_generated_updates_refresh_during_batch_without_losing_selection_or_my_edits(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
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
        window.show()
        app.processEvents()
        try:
            window.fixed_grid.setCurrentCell(1, 3)
            window.fixed_caption_editor.setPlainText("My edit")
            window.generated_grid.clearSelection()
            for row in (0, 2):
                checkbox = window.generated_grid.cellWidget(row, 4)
                QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(7, checkbox.height() // 2))
            self.assertEqual([i.row() for i in window.generated_grid.selectionModel().selectedRows()], [0, 2])
            generated.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nRecovered\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
                "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
                encoding="utf-8",
            )
            window.update_editor()
            self.assertEqual(window.generated_grid.item(0, 3).text(), "Recovered")
            self.assertEqual([i.row() for i in window.generated_grid.selectionModel().selectedRows()], [0, 2])
            self.assertEqual(window.fixed_grid.item(1, 3).text(), "My edit")
            self.assertTrue(window.fixed_dirty)
            self.assertFalse((subtitles / "Episode_v001_my.srt").exists())
        finally:
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
                window.close()
            app.processEvents()

    def test_completed_caption_is_visible_while_next_caption_is_processing(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles = self.folder / "videos", self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n",
            encoding="utf-8",
        )
        script = """
import hashlib, pathlib, sys
from types import SimpleNamespace
import extract_subs, reocr_flagged
path = pathlib.Path(sys.argv[1])
def frames(video, start, end, crop, folder, index, count):
    frame = pathlib.Path(folder) / ('frame%d.png' % index)
    frame.write_bytes(b'crop')
    return [str(frame)]
def recognize(segment, *args, **kwargs):
    if pathlib.Path(segment.mid_frame_path).stem == 'frame2':
        print('WAITING FOR SECOND CAPTION', flush=True)
        input()
        return 'Second recovered', False
    return 'First recovered', False
reocr_flagged.extract_consensus_frames = frames
extract_subs._ocr_segment_with_retry = recognize
args = SimpleNamespace(output_srt=str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       video='video.mp4', metadata_dir=None, consensus_frames=1, engine='tesseract',
                       openai_model='gpt-4o', language='en', llm_correct=False, reocr_flagged=False)
extract_subs.reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4)], (0, 0, 10, 10), None, '', set(), None)
"""
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        process = QProcess(window)
        process.setProgram(sys.executable)
        process.setArguments(["-u", "-c", script, str(generated)])
        process.setWorkingDirectory(str(Path(__file__).parent.resolve()))
        process.readyReadStandardOutput.connect(lambda: window._read_process_output(process))
        process.readyReadStandardError.connect(
            lambda: window._read_process_output(process, True)
        )
        window.batch_process = process
        window._set_running(True)
        try:
            process.start()
            self.assertTrue(process.waitForStarted(5000), process.errorString())
            for _ in range(500):
                if "WAITING FOR SECOND CAPTION" in window.log.toPlainText():
                    break
                QTest.qWait(20)
            self.assertIn("WAITING FOR SECOND CAPTION", window.log.toPlainText())
            self.assertEqual(process.state(), QProcess.Running)
            self.assertEqual(window.generated_grid.item(0, 3).text(), "First recovered")
            self.assertEqual(window.generated_grid.item(1, 3).text(), "Two")
            process.write(b"\n")
            for _ in range(500):
                if process.state() == QProcess.NotRunning:
                    break
                QTest.qWait(20)
            self.assertEqual(process.state(), QProcess.NotRunning)
            self.assertEqual(process.exitCode(), 0)
            window.update_editor()
            self.assertEqual(window.generated_grid.item(1, 3).text(), "Second recovered")
        finally:
            if process.state() != QProcess.NotRunning:
                process.kill()
                process.waitForFinished(5000)
            window.batch_process = None
            window._set_running(False)
            window.close()
            app.processEvents()

    def test_range_run_saves_live_results_and_keeps_them_when_stopped(self):
        app = QApplication.instance() or QApplication([])
        videos, subtitles, crops, tools, scripts = [
            self.folder / name for name in ("videos", "subtitles", "crops", "tools", "scripts")
        ]
        for folder in (videos, subtitles, crops, tools, scripts):
            folder.mkdir()
        (videos / "Episode.mp4").touch()
        (videos / "Other.mp4").touch()
        (crops / "Episode.txt").write_text("0,0,100,100\n", encoding="utf-8")
        (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
        shutil.copyfile(Path(__file__).with_name("run_batch.py"), scripts / "run_batch.py")
        (scripts / "extract_subs.py").write_text(
            "import os, pathlib, shutil, sys\n"
            "pathlib.Path(sys.argv[2]).write_text("
            "'1\\n00:00:03,000 --> 00:00:04,000\\nLive result\\n\\n', encoding='utf-8')\n"
            "checkpoint=pathlib.Path(sys.argv[2]).parent / 'checkpoint-1.srt'\n"
            "shutil.copyfile(sys.argv[2], checkpoint)\n"
            "print('ZIMBO_RANGE_CHECKPOINT ' + checkpoint.name, flush=True)\n"
            "print('[1/2] 50.0% | elapsed 1s | kept 1 entries', flush=True)\n"
            "print('WAITING FOR NEXT CAPTION', flush=True)\n"
            "input()\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        generated = subtitles / "Episode_v001.srt"
        original = (
            "1\n00:00:01,000 --> 00:00:02,000\nBefore\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nOriginal\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nUnprocessed\n\n"
        )
        generated.write_text(original, encoding="utf-8")
        personal = subtitles / "Episode_v001_my.srt"
        personal.write_text(original, encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        window.show()
        app.processEvents()
        process = QProcess(window)
        process.setProgram(sys.executable)
        process.setArguments([
            "-u", str(scripts / "run_batch.py"), "-VideosFolder", str(videos),
            "-OutputFolder", str(subtitles), "-CropsFolder", str(crops),
            "-LogsFolder", str(self.folder / "logs"), "-VideoNames", "|Episode.mp4|",
            "-PythonExe", sys.executable, "-TargetSubtitle", str(generated), "-StartAt", "3.5",
            "-ExpectedHash", hashlib.sha256(generated.read_bytes()).hexdigest(),
        ])
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PATH", str(tools) + os.pathsep + os.environ.get("PATH", ""))
        environment.insert("PYTHONPATH", str(Path(__file__).parent.resolve()))
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.remove("ZIMBO_TEST_SUCCESS")
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(lambda: window._read_process_output(process))
        process.readyReadStandardError.connect(lambda: window._read_process_output(process, True))
        process.finished.connect(window._batch_finished)
        window.batch_process = process
        window._set_running(True)
        try:
            process.start()
            self.assertTrue(process.waitForStarted(5000), process.errorString())
            for _ in range(500):
                if "WAITING FOR NEXT CAPTION" in window.log.toPlainText():
                    break
                QTest.qWait(20)
            self.assertEqual(process.state(), QProcess.Running, window.log.toPlainText())
            self.assertEqual([window.generated_grid.item(row, 3).text() for row in range(3)],
                             ["Before", "Live result", "Unprocessed"])
            self.assertIn("Live result", generated.read_text(encoding="utf-8"))
            self.assertIn("Unprocessed", generated.read_text(encoding="utf-8"))
            self.assertEqual(personal.read_text(encoding="utf-8"), original)
            window.generated_grid.setCurrentCell(1, 3)
            app.processEvents()
            self.assertEqual(window.fixed_grid.currentRow(), 1)
            window.fixed_grid.setCurrentCell(0, 3)
            window.fixed_caption_editor.setPlainText("Unsaved personal edit")
            window.stop_batch()
            for _ in range(500):
                if process.state() == QProcess.NotRunning and window.batch_process is None:
                    break
                QTest.qWait(20)
            self.assertEqual(process.state(), QProcess.NotRunning)
            self.assertEqual(window.generated_grid.item(1, 3).text(), "Live result")
            self.assertEqual(window.generated_grid.item(2, 3).text(), "Unprocessed")
            self.assertEqual(window.fixed_grid.item(0, 3).text(), "Unsaved personal edit")
            self.assertIn("Live result", generated.read_text(encoding="utf-8"))
            self.assertEqual(personal.read_text(encoding="utf-8"), original)
        finally:
            if process.state() != QProcess.NotRunning:
                process.kill()
                process.waitForFinished(5000)
            window.batch_process = None
            with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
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
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "\u202bNew cue")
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

    def test_external_deletions_remain_deleted_after_reload_and_save(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        cues = [
            f"{i}\n00:00:0{start},000 --> 00:00:0{start+1},000\n{text}\n\n"
            for i, start, text in ((1, 1, "One"), (2, 3, "Two"), (3, 5, "Three"))
        ]
        generated = subtitles / "Episode_v001.srt"
        fixed = subtitles / "Episode_v001_my.srt"
        generated.write_text("".join(cues), encoding="utf-8")
        fixed.write_text("".join(cues), encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        fixed.write_text(cues[1].replace("Two", "Edited two"), encoding="utf-8")
        external = fixed.read_bytes()
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
            window.check_external_change()
        self.assertEqual(fixed.read_bytes(), external)
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✕"))
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "Edited two")
        self.assertTrue(window.fixed_grid.item(2, 0).text().startswith("✕"))
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual([cue["text"] for cue in read_document(fixed)["entries"]], ["Edited two"])
        fixed.write_text(cues[0] + cues[1].replace("Two", "Edited two"), encoding="utf-8")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
            window.check_external_change()
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✓"))
        self.assertTrue(window.fixed_grid.item(2, 0).text().startswith("✕"))
        window.close()
        app.processEvents()

    def test_existing_my_missing_cues_are_deleted_but_new_live_cues_are_staged(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        first = "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
        second = "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
        third = "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n"
        generated = subtitles / "Episode_v001.srt"
        fixed = subtitles / "Episode_v001_my.srt"
        generated.write_text(first + second, encoding="utf-8")
        fixed.write_text(second, encoding="utf-8")
        original = fixed.read_bytes()
        window = MainWindow(project_override=self.folder)
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✕"))
        self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✓"))
        generated.write_text(first + second + third, encoding="utf-8")
        window.update_editor()
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✕"))
        self.assertTrue(window.fixed_grid.item(2, 0).text().startswith("✓"))
        self.assertEqual(fixed.read_bytes(), original)
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual([cue["text"] for cue in read_document(fixed)["entries"]], ["Two", "\u202bThree"])
        window.close()
        app.processEvents()

    def test_external_ass_deletion_preserves_remaining_inline_formatting(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        header = (
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
        )
        first = "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,One\n"
        second = "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,{\\i1}Two{\\i0}\n"
        generated = subtitles / "Episode_v001.ass"
        fixed = subtitles / "Episode_v001_my.ass"
        generated.write_text(header + first + second, encoding="utf-8")
        fixed.write_text(header + first + second, encoding="utf-8")
        window = MainWindow(project_override=self.folder)
        fixed.write_text(header + second, encoding="utf-8")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Yes):
            window.check_external_change()
        self.assertTrue(window.fixed_grid.item(0, 0).text().startswith("✕"))
        self.assertTrue(window.save_fixed(show_errors=True))
        self.assertEqual(read_document(fixed)["entries"][0]["text"], "Two")
        self.assertIn("{\\i1}Two{\\i0}", fixed.read_text(encoding="utf-8"))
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

    def test_style_and_rtl_are_staged_until_my_subtitle_is_saved(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.ass"
        generated.write_text(
            "[Script Info]\nPlayResX: 640\nPlayResY: 480\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, Italic, Alignment, MarginL, MarginR, MarginV\n"
            "Style: Default,Arial,20,&H00FFFFFF,&H00000000,0,0,2,10,10,20\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,{\\i1}One{\\i0}\n"
            "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,Two\n"
            "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,Three\n",
            encoding="utf-8",
        )
        original = generated.read_bytes()
        fixed = subtitles / "Episode_v001_my.ass"
        window = MainWindow(project_override=self.folder)
        self.assertTrue(window.style_fixed_button.isEnabled())
        style = read_ass_style(window.fixed_document)
        style.update(primarycolour="#FF0000", alignment=8)
        dialog = SimpleNamespace(exec=lambda: QDialog.Accepted, style_values=lambda: style)
        with patch("zimbo_gui.SubtitleStyleDialog", return_value=dialog):
            window.style_fixed_button.click()
        self.assertEqual(window.video_widget.subtitle_style["primarycolour"], "#FF0000")
        self.assertEqual(window.video_widget.script_resolution, (640, 480))
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
            window.reload_fixed()
        self.assertEqual(window.video_widget.subtitle_style["primarycolour"], "#FFFFFF")
        self.assertFalse(fixed.exists())
        with patch("zimbo_gui.SubtitleStyleDialog", return_value=dialog):
            window.style_fixed_button.click()
        window._toggle_fixed_cue(1)
        grid = window.fixed_grid
        grid.setCurrentCell(0, 0)
        for row in (1, 2):
            grid.selectionModel().select(
                grid.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        window.rtl_button.click()
        self.assertEqual(grid.item(0, 3).text(), "\u202bOne")
        self.assertEqual(grid.item(1, 3).text(), "[Deleted]")
        self.assertEqual(grid.item(2, 3).text(), "\u202bThree")
        self.assertFalse(fixed.exists())
        self.assertEqual(generated.read_bytes(), original)
        self.assertTrue(window.save_fixed(show_errors=True))
        saved = read_document(fixed)
        self.assertEqual([entry["text"] for entry in saved["entries"]], ["\u202bOne", "\u202bThree"])
        self.assertEqual(read_ass_style(saved)["primarycolour"], "#FF0000")
        self.assertIn("\u202b{\\i1}One{\\i0}", saved["_text"])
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
        self.assertEqual(window.fixed_grid.item(1, 3).text(), "\u202bThree")
        with patch("zimbo_gui.QMessageBox.question", return_value=QMessageBox.Discard):
            window.close()
        app.processEvents()

    def test_deleted_cue_survives_overlapping_live_range_checkpoint(self):
        app = QApplication.instance() or QApplication([])
        videos = self.folder / "videos"
        subtitles = self.folder / "subtitles"
        videos.mkdir()
        subtitles.mkdir()
        (videos / "Episode.mp4").touch()
        generated = subtitles / "Episode_v001.srt"
        generated.write_text(
            "1\n00:00:03,000 --> 00:00:05,000\nOld\n\n", encoding="utf-8",
        )
        window = MainWindow(project_override=self.folder)
        try:
            window._fixed_cell_clicked(0, 0)
            generated.write_text(
                "1\n00:00:03,000 --> 00:00:04,000\nNew\n\n"
                "2\n00:00:03,000 --> 00:00:05,000\nOld\n\n", encoding="utf-8",
            )
            window.update_editor()
            self.assertEqual(window.generated_grid.rowCount(), 2)
            self.assertEqual(window.generated_grid.item(0, 3).text(), "New")
            self.assertTrue(window.fixed_grid.item(1, 0).text().startswith("✕"))
        finally:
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
