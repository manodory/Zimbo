import json
import tempfile
import unittest
from pathlib import Path

from caption_metadata import (
    load_caption_crop,
    load_deleted_cues,
    save_deleted_cues,
    write_caption_crop_mapping,
)


class CaptionMetadataTests(unittest.TestCase):
    def test_mapping_persists_project_relative_cue_crop_and_checks_subtitle_hash(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "videos" / "episode.mp4"
            subtitle = root / "subtitles" / "episode_v001.srt"
            frame = root / "frame.png"
            video.parent.mkdir()
            subtitle.parent.mkdir()
            video.write_bytes(b"video")
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n",
                encoding="utf-8",
            )
            frame.write_bytes(b"png test data")

            mapping_path = write_caption_crop_mapping(
                str(root / "metadata"),
                str(subtitle),
                str(video),
                [(1.0, 2.0, "Hello", str(frame))],
            )
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

            self.assertEqual(mapping_path.parent.parent.parent, root / "metadata")
            self.assertEqual(mapping["subtitle"], "subtitles/episode_v001.srt")
            self.assertEqual(mapping["video"], "videos/episode.mp4")
            self.assertEqual(mapping["cues"][0]["index"], 1)
            self.assertEqual(
                load_caption_crop(str(root), str(subtitle), 1),
                root / mapping["cues"][0]["image"],
            )
            self.assertIsNone(load_caption_crop(str(root), str(subtitle), 2))

            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nChanged\n",
                encoding="utf-8",
            )
            self.assertIsNone(load_caption_crop(str(root), str(subtitle), 1))

    def test_mapping_rejects_files_outside_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "project"
            root.mkdir()
            outside_video = Path(temp_dir) / "episode.mp4"
            outside_subtitle = Path(temp_dir) / "episode.srt"
            outside_video.touch()
            outside_subtitle.touch()

            with self.assertRaisesRegex(ValueError, "inside the project folder"):
                write_caption_crop_mapping(
                    root / "metadata",
                    outside_subtitle,
                    outside_video,
                    [],
                )

    def test_mapping_cannot_load_an_image_outside_the_project(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "episode.mp4"
            subtitle = root / "episode.srt"
            frame = root / "frame.png"
            video.write_bytes(b"video")
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n",
                encoding="utf-8",
            )
            frame.write_bytes(b"png test data")
            mapping_path = write_caption_crop_mapping(
                root / "metadata",
                subtitle,
                video,
                [(1.0, 2.0, "Hello", str(frame))],
            )
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            mapping["cues"][0]["image"] = "../outside.png"
            mapping_path.write_text(json.dumps(mapping), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "escapes the project folder"):
                load_caption_crop(root, subtitle, 1)

    def test_partial_crop_mapping_update_preserves_other_saved_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "episode.mp4"
            subtitle = root / "episode.srt"
            first_frame = root / "first.png"
            second_frame = root / "second.png"
            video.write_bytes(b"video")
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n",
                encoding="utf-8",
            )
            first_frame.write_bytes(b"first crop")
            second_frame.write_bytes(b"second crop")

            write_caption_crop_mapping(
                root / "metadata",
                subtitle,
                video,
                [(3.0, 4.0, "Two", str(second_frame), 2)],
            )
            write_caption_crop_mapping(
                root / "metadata",
                subtitle,
                video,
                [(1.0, 2.0, "One", str(first_frame), 1)],
            )

            self.assertIsNotNone(load_caption_crop(root, subtitle, 1))
            self.assertIsNotNone(load_caption_crop(root, subtitle, 2))

    def test_mapping_update_after_resume_preserves_unchanged_timed_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "episode.mp4"
            subtitle = root / "episode.srt"
            first_frame = root / "first.png"
            second_frame = root / "second.png"
            video.write_bytes(b"video")
            first_frame.write_bytes(b"first crop")
            second_frame.write_bytes(b"second crop")
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n",
                encoding="utf-8",
            )
            write_caption_crop_mapping(
                root / "metadata",
                subtitle,
                video,
                [(1.0, 2.0, "One", str(first_frame), 1)],
            )

            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n",
                encoding="utf-8",
            )
            write_caption_crop_mapping(
                root / "metadata",
                subtitle,
                video,
                [(3.0, 4.0, "Two", str(second_frame), 2)],
            )

            self.assertIsNotNone(load_caption_crop(root, subtitle, 1))
            self.assertIsNotNone(load_caption_crop(root, subtitle, 2))

    def test_deleted_cues_survive_appends_and_text_edits_but_not_timing_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            subtitle = root / "episode.srt"
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n",
                encoding="utf-8",
            )
            deleted = {
                1: {
                    "start": "00:00:01,000",
                    "end": "00:00:02,000",
                    "fixed_start": "00:00:01,000",
                    "fixed_end": "00:00:02,000",
                }
            }

            save_deleted_cues(root, subtitle, deleted)

            self.assertEqual(load_deleted_cues(root, subtitle), deleted)
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nNew\n\n",
                encoding="utf-8",
            )
            self.assertEqual(load_deleted_cues(root, subtitle), deleted)
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nChanged\n\n",
                encoding="utf-8",
            )
            self.assertEqual(load_deleted_cues(root, subtitle), deleted)
            subtitle.write_text(
                "1\n00:00:01,500 --> 00:00:02,000\nChanged\n\n",
                encoding="utf-8",
            )
            self.assertEqual(load_deleted_cues(root, subtitle), {})


if __name__ == "__main__":
    unittest.main()
