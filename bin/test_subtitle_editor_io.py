import hashlib
import tempfile
import unittest
from pathlib import Path

from subtitle_editor_io import (
    align_fixed_entries,
    fix_rtl_unicode_controls,
    insert_document_entry,
    read_document,
    read_ass_style,
    sync_fixed,
    timestamp_to_seconds,
    update_ass_style,
    write_document,
    write_staged_document,
)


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

    def test_rtl_controls_are_per_line_and_idempotent(self):
        fixed = fix_rtl_unicode_controls("English\u202b text\r\n\n\u200fHebrew\u202c")
        self.assertEqual(fixed, "\u202bEnglish text\r\n\u202b\n\u202b\u200fHebrew\u202c")
        self.assertEqual(fix_rtl_unicode_controls(fixed), fixed)

    def test_staged_rtl_preserves_ass_inline_tags(self):
        source = self.root / "source.ass"
        target = self.root / "my.ass"
        source.write_text(
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,{\\i1}One{\\i0}\\NTwo\n",
            encoding="utf-8",
        )
        document = read_document(source)
        cue = dict(document["entries"][0], _source_index=0)
        cue["text"] = fix_rtl_unicode_controls(cue["text"])
        write_staged_document(document, target, [cue], expected_sha256=None)
        self.assertIn("\u202b{\\i1}One{\\i0}\\N\u202bTwo", target.read_text(encoding="utf-8"))
        self.assertEqual(read_document(target)["entries"][0]["text"], cue["text"])

    def test_ass_styles_are_staged_for_all_styles_and_preserve_other_fields(self):
        source = self.root / "source.ass"
        target = self.root / "my.ass"
        source.write_text(
            "[Script Info]\nTitle: Kept\n[V4+ Styles]\n"
            "Format: Name, Fontsize, Fontname, PrimaryColour, OutlineColour, Bold, Italic, Alignment, MarginL, MarginR, MarginV, Other\n"
            "Style: Default,20,Arial,&H12FFFFFF,&H34000000,0,0,2,10,10,20,Keep\n"
            "Style: Other,18,Arial,&H56AAAAAA,&H78000000,0,0,8,2,3,4,AlsoKeep\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,Caption\n",
            encoding="utf-8",
        )
        original = source.read_bytes()
        document = read_document(source)
        style = read_ass_style(document)
        style.update(fontname="Tahoma", fontsize=30, primarycolour="#112233",
                     outlinecolour="#445566", alignment=9, marginv=40, bold=True)
        staged = update_ass_style(document, style)
        self.assertEqual(source.read_bytes(), original)
        self.assertFalse(target.exists())
        self.assertEqual(read_ass_style(staged), style)
        entries = [dict(document["entries"][0], _source_index=0)]
        write_staged_document(staged, target, entries, expected_sha256=None)
        saved = target.read_text(encoding="utf-8")
        self.assertIn("Default,30,Tahoma,&H12332211,&H34665544,-1,0,9,10,10,40,Keep", saved)
        self.assertIn("Other,30,Tahoma,&H56332211,&H78665544,-1,0,9,10,10,40,AlsoKeep", saved)
        self.assertIn("Title: Kept", saved)

    def test_staged_ass_inserts_and_deletes_without_losing_source_styles(self):
        source = self.root / "source.ass"
        target = self.root / "fixed.ass"
        source.write_text(
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 1,0:00:01.00,0:00:02.00,First,Speaker,One\n"
            "Dialogue: 2,0:00:03.00,0:00:04.00,Second,Speaker,Two\n"
            "Dialogue: 3,0:00:05.00,0:00:06.00,Third,Speaker,{\\i1}Three{\\i0}\n",
            encoding="utf-8",
        )
        document = read_document(source)
        entries = [
            dict(document["entries"][0], _source_index=0),
            {"start": "0:00:02.20", "end": "0:00:02.80", "text": "New", "_source_index": None},
            dict(document["entries"][2], _source_index=2),
        ]

        write_staged_document(document, target, entries, expected_sha256=None)

        text = target.read_text(encoding="utf-8")
        self.assertIn("1,0:00:01.00,0:00:02.00,First,Speaker,One", text)
        self.assertIn("3,0:00:05.00,0:00:06.00,Third,Speaker,{\\i1}Three{\\i0}", text)
        self.assertEqual(
            [entry["text"] for entry in read_document(target)["entries"]],
            ["One", "New", "Three"],
        )

    def test_ass_save_removes_a_middle_dialogue_by_source_index(self):
        path = self.root / "episode.ass"
        path.write_text(
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,One\n"
            "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,Two\n"
            "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,Three\n",
            encoding="utf-8",
        )
        document = read_document(path)

        write_document(
            path,
            [document["entries"][0], document["entries"][2]],
            deleted_indices={1},
        )

        entries = read_document(path)["entries"]
        self.assertEqual([entry["text"] for entry in entries], ["One", "Three"])

    def test_srt_restore_inserts_generated_cue_at_its_original_position(self):
        path = self.root / "episode_fixed.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )

        insert_document_entry(
            path,
            {
                "start": "00:00:03,000",
                "end": "00:00:04,000",
                "text": "Restored",
            },
            1,
        )

        self.assertEqual(
            [entry["text"] for entry in read_document(path)["entries"]],
            ["One", "Restored", "Three"],
        )

    def test_ass_restore_inserts_cue_without_reordering_existing_dialogues(self):
        path = self.root / "episode_fixed.ass"
        path.write_text(
            "[Script Info]\nTitle: Preserve\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,One\n"
            "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,Three\n",
            encoding="utf-8",
        )

        insert_document_entry(
            path,
            {
                "start": "0:00:03.00",
                "end": "0:00:04.00",
                "text": "Restored",
            },
            1,
        )

        result = read_document(path)
        self.assertEqual(
            [entry["text"] for entry in result["entries"]],
            ["One", "Restored", "Three"],
        )
        self.assertIn("Title: Preserve", result["_text"])

    def test_sync_removes_deleted_ass_dialogue_and_preserves_alignment(self):
        generated = self.root / "episode_v001.ass"
        fixed = self.root / "episode_v001_fixed.ass"
        generated.write_text(
            "[Events]\nFormat: Layer, Start, End, Style, Name, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,One\n"
            "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,Two\n"
            "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,Three\n",
            encoding="utf-8",
        )
        deleted = {
            2: {
                "start": "0:00:03.00",
                "end": "0:00:04.00",
                "fixed_start": "0:00:03.00",
                "fixed_end": "0:00:04.00",
            }
        }

        sync_fixed(generated, fixed, deleted_cues=deleted)

        self.assertEqual(
            [entry["text"] for entry in read_document(fixed)["entries"]],
            ["One", "Three"],
        )
        aligned = align_fixed_entries(
            read_document(generated)["entries"],
            [
                dict(entry, _source_index=index)
                for index, entry in enumerate(read_document(fixed)["entries"])
            ],
            deleted_cues=deleted,
        )
        self.assertEqual(
            [entry.get("_source_index") for entry in aligned],
            [0, None, 1],
        )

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

    def test_deleted_fixed_cue_is_omitted_from_file_but_aligned_as_placeholder(self):
        generated = self.root / "episode_v001.srt"
        fixed = self.root / "episode_v001_fixed.srt"
        generated.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n",
            encoding="utf-8",
        )
        sync_fixed(generated, fixed)
        deleted = {
            2: {
                "start": "00:00:03,000",
                "end": "00:00:04,000",
                "fixed_start": "00:00:03,000",
                "fixed_end": "00:00:04,000",
            }
        }

        result = sync_fixed(generated, fixed, deleted_cues=deleted)
        aligned = align_fixed_entries(
            read_document(generated)["entries"],
            result["entries"],
            deleted_cues=deleted,
        )

        self.assertEqual([entry["text"] for entry in result["entries"]], ["One", "Three"])
        self.assertEqual(
            [entry["text"] for entry in aligned],
            ["One", "[Deleted]", "Three"],
        )
        self.assertTrue(aligned[1]["_deleted"])

    def test_alignment_prefers_the_closest_cue_when_starts_are_nearby(self):
        generated = [
            {"start": "00:00:01,000", "end": "00:00:01,300", "text": "Deleted"},
            {"start": "00:00:01,500", "end": "00:00:02,000", "text": "Kept"},
        ]
        fixed = [dict(generated[1], _source_index=0)]
        aligned = align_fixed_entries(generated, fixed, allow_missing=True)
        self.assertIsNone(aligned[0].get("_source_index"))
        self.assertEqual(aligned[1]["_source_index"], 0)

    def test_timestamp_to_seconds_handles_srt_and_ass(self):
        self.assertEqual(timestamp_to_seconds("00:01:02,500"), 62.5)
        self.assertEqual(timestamp_to_seconds("0:01:02.50"), 62.5)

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
