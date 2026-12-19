import json
import tempfile
import unittest
import uuid
import winreg
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QDialog

import secure_key
from zimbo_gui import MainWindow, migrate_settings_folder


class SecureKeyTests(unittest.TestCase):
    def test_existing_settings_folder_is_renamed_before_secure_key_migration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = Path(temp_dir) / ".user-data"
            previous = data_root / "SubsOCRExtract_Batch"
            previous.mkdir(parents=True)
            (previous / "config.json").write_text(
                json.dumps({"OpenAiApiKey": "dummy-test-key", "DarkMode": True}),
                encoding="utf-8",
            )
            path = data_root / "config.json"
            window = SimpleNamespace(_secret_storage_error=False)
            with patch("zimbo_gui.config_path", return_value=path), \
                 patch("zimbo_gui.load_openai_key", return_value=None), \
                 patch("zimbo_gui.save_openai_key") as save:
                values = MainWindow._load_settings(window)
            save.assert_called_once_with("dummy-test-key")
            self.assertTrue(values["DarkMode"])
            self.assertFalse(previous.exists())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"DarkMode": True})

    def test_settings_folder_migration_refuses_ambiguous_candidates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = Path(temp_dir) / ".user-data"
            for name in ("SubsOCRExtract_Batch", "Zimbo"):
                folder = data_root / name
                folder.mkdir(parents=True)
                (folder / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "multiple settings folders"):
                migrate_settings_folder(data_root / "config.json")
            self.assertTrue((data_root / "SubsOCRExtract_Batch" / "config.json").is_file())
            self.assertTrue((data_root / "Zimbo" / "config.json").is_file())

    def test_existing_destination_does_not_overwrite_old_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = Path(temp_dir) / ".user-data"
            previous = data_root / "SubsOCRExtract_Batch"
            previous.mkdir(parents=True)
            (previous / "config.json").write_text('{"DarkMode": true}', encoding="utf-8")
            destination = data_root / "config.json"
            destination.write_text('{"DarkMode": false}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "multiple settings folders"):
                migrate_settings_folder(destination)
            self.assertTrue(json.loads((previous / "config.json").read_text())["DarkMode"])
            self.assertFalse(json.loads(destination.read_text())["DarkMode"])

    def test_identical_legacy_copy_does_not_block_existing_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_root = Path(temp_dir) / ".user-data"
            previous = data_root / "SubsOCRExtract_Batch"
            previous.mkdir(parents=True)
            content = b'{"DarkMode": true}'
            legacy = previous / "config.json"
            legacy.write_bytes(content)
            destination = data_root / "config.json"
            destination.write_bytes(content)
            migrate_settings_folder(destination)
            self.assertEqual(destination.read_bytes(), content)
            self.assertEqual(legacy.read_bytes(), content)

    def test_dpapi_registry_round_trip_and_clear(self):
        registry_path = rf"Software\Zimbo-Test-{uuid.uuid4().hex}"
        with patch.object(secure_key, "_REGISTRY_PATH", registry_path):
            try:
                self.assertIsNone(secure_key.load_openai_key())
                secure_key.save_openai_key("dummy-test-key")
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, registry_path) as key:
                    value, kind = winreg.QueryValueEx(key, "OpenAiApiKey")
                self.assertEqual(kind, winreg.REG_BINARY)
                self.assertNotIn(b"dummy-test-key", value)
                self.assertEqual(secure_key.load_openai_key(), "dummy-test-key")
                secure_key.save_openai_key("")
                self.assertIsNone(secure_key.load_openai_key())
            finally:
                try:
                    winreg.DeleteKey(winreg.HKEY_CURRENT_USER, registry_path)
                except FileNotFoundError:
                    pass

    def test_plaintext_key_migrates_only_after_secure_save(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(
                json.dumps({"OpenAiApiKey": "dummy-test-key", "DarkMode": True}),
                encoding="utf-8",
            )
            window = SimpleNamespace(_secret_storage_error=False)
            with patch("zimbo_gui.config_path", return_value=path), \
                 patch("zimbo_gui.load_openai_key", return_value=None), \
                 patch("zimbo_gui.save_openai_key") as save:
                settings = MainWindow._load_settings(window)
            save.assert_called_once_with("dummy-test-key")
            self.assertEqual(settings["OpenAiApiKey"], "dummy-test-key")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"DarkMode": True})

    def test_migration_failure_preserves_plaintext_and_blocks_settings_save(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            original = json.dumps({"OpenAiApiKey": "dummy-test-key"})
            path.write_text(original, encoding="utf-8")
            window = SimpleNamespace(_secret_storage_error=False)
            with patch("zimbo_gui.config_path", return_value=path), \
                 patch("zimbo_gui.load_openai_key", return_value=None), \
                 patch("zimbo_gui.save_openai_key", side_effect=OSError("registry unavailable")), \
                 patch("zimbo_gui.QMessageBox.warning"), \
                 patch("zimbo_gui.QMessageBox.critical"):
                MainWindow._load_settings(window)
                self.assertTrue(window._secret_storage_error)
                self.assertFalse(MainWindow._save_settings(window))
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_conflicting_keys_do_not_overwrite_either_copy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            original = json.dumps({"OpenAiApiKey": "old-dummy-key"})
            path.write_text(original, encoding="utf-8")
            window = SimpleNamespace(_secret_storage_error=False)
            with patch("zimbo_gui.config_path", return_value=path), \
                 patch("zimbo_gui.load_openai_key", return_value="other-dummy-key"), \
                 patch("zimbo_gui.save_openai_key") as save, \
                 patch("zimbo_gui.QMessageBox.warning"):
                MainWindow._load_settings(window)
            self.assertTrue(window._secret_storage_error)
            save.assert_not_called()
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_application_settings_never_save_plaintext_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            window = SimpleNamespace(
                _secret_storage_error=False,
                settings={"OpenAiApiKey": "dummy-test-key", "DarkMode": True},
                _project_file=lambda: Path(temp_dir) / "project.json",
            )
            with patch("zimbo_gui.config_path", return_value=path):
                self.assertTrue(MainWindow._save_settings(window))
            self.assertNotIn("OpenAiApiKey", json.loads(path.read_text(encoding="utf-8")))
            self.assertNotIn("dummy-test-key", path.read_text(encoding="utf-8"))

    def test_saving_gui_settings_updates_protected_key_and_scrubs_legacy_copy(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "config.json"
            with patch("zimbo_gui.config_path", return_value=path), \
                 patch("zimbo_gui.load_openai_key", return_value=None):
                window = MainWindow(project_override=root)
                path.write_text(json.dumps({"OpenAiApiKey": "old-dummy-key"}), encoding="utf-8")
                values = {"OpenAiApiKey": "new-dummy-key", "SuryaDatasetDir": ""}
                with patch("zimbo_gui.save_openai_key") as save, \
                     patch.object(window, "_save_project_settings", return_value=True), \
                     patch("zimbo_gui.SettingsDialog") as dialog_class:
                    dialog_class.return_value.exec.return_value = QDialog.Accepted
                    dialog_class.return_value.values.return_value = values
                    window.open_settings()
                save.assert_called_once_with("new-dummy-key")
                self.assertEqual(window.settings["OpenAiApiKey"], "new-dummy-key")
                self.assertNotIn("OpenAiApiKey", json.loads(path.read_text(encoding="utf-8")))
                window.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
