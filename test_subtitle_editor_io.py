import hashlib
import tempfile
import unittest
from pathlib import Path

from subtitle_editor_io import read_document, sync_fixed, write_document


class SubtitleEditorIoTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_srt_edits_preserve_multiline_text_and_update_timing(self):
        path = self.root / "episode.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nFirst line\nSecond line\n\n",
            encoding="utf-8-sig",
        )
        document = read_document(path)
        self.assertEqual(document["entries"][0]["text"], "First line\nSecond line")
        edited = dict(document["entries"][0], start="00:00:01,250", text="Corrected")

        write_document(path, [edited])

        self.assertEqual(
            path.read_text(encoding="utf-8-sig"),
            "1\n00:00:01,250 --> 00:00:02,000\nCorrected\n\n",
        )

    def test_srt_save_preserves_original_cue_display_settings(self):
        path = self.root / "positioned.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000 X1:10 X2:90\nCaption\n\n",
            encoding="utf-8",
        )
        document = read_document(path)

        write_document(path, [{
            "start": document["entries"][0]["start"],
            "end": document["entries"][0]["end"],
            "text": "Corrected",
        }])

        self.assertIn("00:00:01,000 --> 00:00:02,000 X1:10 X2:90", path.read_text(encoding="utf-8"))
        self.assertIn("Corrected", path.read_text(encoding="utf-8"))

    def test_ass_edits_preserve_header_and_dialogue_fields(self):
        path = self.root / "episode.ass"
        original = (
            "[Script Info]\r\nTitle: Keep this\r\n"
            "[V4+ Styles]\r\nStyle: Default,Arial,24\r\n"
            "[Events]\r\nFormat: Layer, Start, End, Style, Name, Text\r\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Hello\\Nworld\r\n"
        )
        path.write_bytes(b"\xef\xbb\xbf" + original.encode("utf-8"))
        document = read_document(path)
        edited = dict(document["entries"][0], end="0:00:02.50", text="Corrected")

        write_document(path, [edited])

        result = path.read_bytes()
        self.assertTrue(result.startswith(b"\xef\xbb\xbf"))
        content = result[3:].decode("utf-8")
        self.assertIn("Title: Keep this", content)
        self.assertIn("Dialogue: 0,0:00:01.00,0:00:02.50,Default,,Corrected", content)

    def test_ass_text_edit_refuses_to_drop_inline_tags(self):
        path = self.root / "styled.ass"
        path.write_text(
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,{\\i1}Styled{\\i0}\n",
            encoding="utf-8",
        )
        document = read_document(path)

        with self.assertRaisesRegex(ValueError, "inline formatting"):
            write_document(path, [dict(document["entries"][0], text="Changed")])

    def test_sync_creates_fixed_then_appends_without_overwriting_corrections(self):
        generated = self.root / "episode_v001.srt"
        fixed = self.root / "episode_v001_fixed.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nRaw one\n\n",
            encoding="utf-8",
        )

        first = sync_fixed(generated, fixed)
        self.assertTrue(first["created"])
        fixed.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nManual correction\n\n",
            encoding="utf-8",
        )
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nChanged OCR\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nNew cue\n\n",
            encoding="utf-8",
        )

        result = sync_fixed(generated, fixed)

        self.assertEqual(result["added"], 1)
        self.assertEqual(result["entries"][0]["text"], "Manual correction")
        self.assertEqual(result["entries"][1]["text"], "New cue")

    def test_invalid_times_are_rejected(self):
        path = self.root / "episode.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nCaption\n\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "end time"):
            write_document(path, [{
                "start": "00:00:03,000",
                "end": "00:00:02,000",
                "text": "Caption",
            }])

    def test_write_refuses_to_replace_a_file_changed_since_load(self):
        path = self.root / "episode.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n",
            encoding="utf-8",
        )
        document = read_document(path)
        expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nExternal edit\n\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "changed on disk"):
            write_document(path, document["entries"], expected_sha256=expected_hash)

        self.assertIn("External edit", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
