import os
import tempfile
import unittest
from unittest.mock import patch

from extract_subs import read_ass, read_srt, write_ass, write_srt


class SubtitleFormatTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_srt_round_trip_preserves_multiline_text_and_timing(self):
        path = os.path.join(self.temp_dir.name, "sample.srt")
        entries = [(1.234, 2.678, "שלום,\nעולם")]

        write_srt(path, entries)

        self.assertEqual(read_srt(path), [(1.234, 2.678, "שלום,\nעולם")])

    def test_srt_reader_accepts_utf8_bom(self):
        path = os.path.join(self.temp_dir.name, "bom.srt")
        with open(path, "w", encoding="utf-8-sig") as handle:
            handle.write("1\n00:00:01,000 --> 00:00:02,000\nשלום\n")

        self.assertEqual(read_srt(path), [(1.0, 2.0, "שלום")])

    def test_ass_round_trip_preserves_commas_multiline_text_and_timing(self):
        path = os.path.join(self.temp_dir.name, "sample.ass")
        entries = [(1.23, 2.67, "שלום,\nעולם")]

        write_ass(path, entries)

        self.assertEqual(read_ass(path), [(1.23, 2.67, "שלום,\nעולם")])

    def test_ass_reader_strips_style_tags_and_reads_ass_line_breaks(self):
        path = os.path.join(self.temp_dir.name, "styled.ass")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                "[Events]\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\i1}שלום\\Nעולם{\\i0}\n"
            )

        self.assertEqual(read_ass(path), [(1.0, 2.0, "שלום\nעולם")])

    def test_failed_checkpoint_does_not_replace_existing_subtitle(self):
        for extension, writer in (("srt", write_srt), ("ass", write_ass)):
            with self.subTest(format=extension):
                path = os.path.join(self.temp_dir.name, f"sample.{extension}")
                with open(path, "wb") as stream:
                    stream.write(b"previous")
                with self.assertRaises(IndexError):
                    writer(path, [(1.0, 2.0, "valid"), (3.0,)])
                with open(path, "rb") as stream:
                    self.assertEqual(stream.read(), b"previous")

    def test_checkpoint_retries_temporary_windows_file_lock(self):
        path = os.path.join(self.temp_dir.name, "locked.ass")
        error = PermissionError("locked")
        error.winerror = 5
        real_replace = os.replace
        calls = []

        def replace_after_lock(source, target):
            calls.append((source, target))
            if len(calls) < 3:
                raise error
            real_replace(source, target)

        with patch("extract_subs.os.replace", side_effect=replace_after_lock), patch("extract_subs.time.sleep") as sleep:
            write_ass(path, [(1.0, 2.0, "caption")])
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(read_ass(path), [(1.0, 2.0, "caption")])

    def test_permanent_file_lock_preserves_existing_checkpoint(self):
        path = os.path.join(self.temp_dir.name, "locked.ass")
        with open(path, "wb") as stream:
            stream.write(b"previous")
        error = PermissionError("locked")
        error.winerror = 5
        with patch("extract_subs.os.replace", side_effect=error), patch("extract_subs.time.sleep"):
            with self.assertRaisesRegex(PermissionError, "Close it and resume"):
                write_ass(path, [(1.0, 2.0, "caption")])
        with open(path, "rb") as stream:
            self.assertEqual(stream.read(), b"previous")
        self.assertEqual(os.listdir(self.temp_dir.name), ["locked.ass"])


if __name__ == "__main__":
    unittest.main()
