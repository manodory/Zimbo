import os
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from caption_metadata import load_caption_crop
from extract_subs import (
    OCR_REVIEW_MARKER,
    Segment,
    _edge_crop_review_callback,
    _ocr_tesseract_frame_consensus,
    _ocr_tesseract_high_confidence,
    _ocr_tesseract_fallback,
    _ocr_segment_with_retry,
    _ollama_chat,
    _resume_segment_index,
    _looks_garbled,
    binarize,
    find_segments,
    llm_correct_entries,
    llm_correct_text,
    main,
    ocr_openai,
    ocr_surya,
    read_srt,
    reprocess_selected_cues,
    reprocess_single_cue,
    ocr_with_review,
)
from fine_tune_surya import validate_dataset


class SubtitleColorTests(unittest.TestCase):
    def test_ollama_usage_is_recorded_before_sending_a_request(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "used"

            def open_request(_request, timeout):
                self.assertTrue(marker.is_file())
                return io.BytesIO(b'{"message":{"content":"corrected"}}')

            with patch.dict(os.environ, {"ZIMBO_OLLAMA_USAGE_MARKER": str(marker)}), \
                    patch("extract_subs._OLLAMA_USAGE_REPORTED", False), \
                    patch("urllib.request.urlopen", side_effect=open_request):
                self.assertEqual(_ollama_chat("http://127.0.0.1:11434", "model", "prompt"), "corrected")

    def test_selected_cue_runs_ocr_and_llm_without_touching_other_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "episode.srt")
            personal = os.path.join(temp_dir, "episode_my.srt")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(
                    "1\n00:00:01,000 --> 00:00:02,000\nBefore\n\n"
                    "2\n00:00:03,000 --> 00:00:04,000\nOriginal\n\n"
                    "3\n00:00:05,000 --> 00:00:06,000\nAfter\n\n"
                )
            with open(personal, "wb") as stream:
                stream.write(b"personal edits")
            with open(path, "rb") as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            args = SimpleNamespace(
                output_srt=path, expected_sha256=digest, cue_index=2,
                cue_start=3.0, cue_end=4.0, video="video.mp4",
                consensus_frames=3, engine="surya", openai_model="gpt-4o",
                language="en", llm_correct=True, llm_model="model",
                llm_host="host", reocr_flagged=False, metadata_dir=None,
            )
            with patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b", "c"]) as frames, \
                    patch("extract_subs._ocr_segment_with_retry", return_value=("OCR result", False)), \
                    patch("extract_subs.llm_correct_text", return_value="Corrected") as llm:
                reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(frames.call_args.args[1:3], (3.0, 4.0))
            self.assertEqual(llm.call_args.args[:3], ("OCR result", "Before", "After"))
            self.assertEqual([entry[2] for entry in read_srt(path)], ["Before", "Corrected", "After"])
            with open(personal, "rb") as stream:
                self.assertEqual(stream.read(), b"personal edits")

    def test_selected_cue_refuses_uncertain_results_and_external_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "episode.srt")
            original = b"1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n"
            with open(path, "wb") as stream:
                stream.write(original)
            args = SimpleNamespace(
                output_srt=path, expected_sha256=hashlib.sha256(original).hexdigest(),
                cue_index=1, cue_start=1.0, cue_end=2.0, video="video.mp4",
                consensus_frames=1, engine="tesseract", openai_model="gpt-4o",
                language="en", llm_correct=False, reocr_flagged=False, metadata_dir=None,
            )
            with patch("reocr_flagged.extract_consensus_frames", return_value=["frame"]), \
                    patch("extract_subs._ocr_segment_with_retry", return_value=(OCR_REVIEW_MARKER, False)):
                with self.assertRaisesRegex(RuntimeError, "still uncertain"):
                    reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)
            with open(path, "rb") as stream:
                self.assertEqual(stream.read(), original)
            with open(path, "ab") as stream:
                stream.write(b"external")
            with self.assertRaisesRegex(ValueError, "changed since"):
                reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)

    def test_selected_surya_cue_retries_with_frame_consensus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "episode.srt")
            original = b"1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n"
            with open(path, "wb") as stream:
                stream.write(original)
            args = SimpleNamespace(
                output_srt=path, expected_sha256=hashlib.sha256(original).hexdigest(),
                cue_index=1, cue_start=1.0, cue_end=2.0, video="video.mp4",
                consensus_frames=3, engine="surya", openai_model="gpt-4o",
                language="en", llm_correct=False, reocr_flagged=False, metadata_dir=None,
            )
            with patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b", "c"]), \
                    patch("extract_subs._ocr_segment_with_retry", return_value=(OCR_REVIEW_MARKER, False)), \
                    patch("extract_subs._ocr_tesseract_high_confidence",
                          side_effect=["Recovered caption", "Recovered caption", "Other caption"]):
                reprocess_single_cue(args, (0, 0, 10, 10), (180, 189, 190), "", set(), None)
            self.assertEqual(read_srt(path)[0][2], "Recovered caption")

    def test_tesseract_frame_retry_rejects_disagreement_and_short_samples(self):
        with patch("extract_subs._ocr_tesseract_high_confidence",
                   side_effect=["First caption", "Second caption", ""]):
            self.assertEqual(_ocr_tesseract_frame_consensus(["a", "b", "c"], "en", set()), "")
        with patch("extract_subs._ocr_tesseract_high_confidence") as ocr:
            self.assertEqual(_ocr_tesseract_frame_consensus(["a", "b"], "en", set()), "")
            ocr.assert_not_called()

    def test_strict_tesseract_retry_rejects_low_confidence_words(self):
        rows = (
            "text\tconf\tblock_num\tpar_num\tline_num\n"
            "Clear\t95\t1\t1\t1\n"
            "uncertain\t30\t1\t1\t1\n"
        )
        result = SimpleNamespace(stdout=rows)
        with tempfile.TemporaryDirectory() as temp_dir:
            image = os.path.join(temp_dir, "frame.png")
            Image.new("RGB", (20, 10), "white").save(image)
            with patch("extract_subs.subprocess.run", return_value=result):
                self.assertEqual(
                    _ocr_tesseract_high_confidence(image, language="en", min_confidence=70,
                                                   require_all_words=True), ""
                )

    def test_selected_cue_gpt_fallback_and_concurrent_edit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "episode.srt")
            original = b"1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n"
            with open(path, "wb") as stream:
                stream.write(original)
            args = SimpleNamespace(
                output_srt=path, expected_sha256=hashlib.sha256(original).hexdigest(),
                cue_index=1, cue_start=1.0, cue_end=2.0, video="video.mp4",
                consensus_frames=1, engine="tesseract", openai_model="gpt-4o",
                language="en", llm_correct=False, reocr_flagged=True, metadata_dir=None,
            )
            with patch("reocr_flagged.extract_consensus_frames", return_value=["frame"]), \
                    patch("extract_subs._ocr_segment_with_retry", return_value=(OCR_REVIEW_MARKER, True)), \
                    patch("extract_subs.ocr_openai", return_value="Recovered caption"):
                reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(read_srt(path)[0][2], "Recovered caption")

            with open(path, "wb") as stream:
                stream.write(original)

            def edit_during_ocr(*_args, **_kwargs):
                with open(path, "wb") as stream:
                    stream.write(b"external edit")
                return "New caption", False

            with patch("reocr_flagged.extract_consensus_frames", return_value=["frame"]), \
                    patch("extract_subs._ocr_segment_with_retry", side_effect=edit_during_ocr):
                with self.assertRaisesRegex(ValueError, "changed"):
                    reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)
            with open(path, "rb") as stream:
                self.assertEqual(stream.read(), b"external edit")

    def test_multiple_cues_continue_after_failure_and_preserve_personal_subtitle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "episode.srt"
            video = root / "episode.mp4"
            video.touch()
            personal = root / "episode_my.srt"
            personal.write_text("personal edits", encoding="utf-8")
            original = (
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
                "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n"
                "4\n00:00:07,000 --> 00:00:08,000\nFour\n\n"
            )
            path.write_text(original, encoding="utf-8")
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                video=str(video), metadata_dir=str(root / "metadata"), consensus_frames=1,
                engine="tesseract", openai_model="gpt-4o", language="en",
                llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, index, _count):
                frame = Path(folder) / f"frame{index}.png"
                frame.write_bytes(f"crop{index}".encode())
                return [str(frame)]

            def recognize(segment, *_args, **_kwargs):
                index = Path(segment.mid_frame_path).stem[-1]
                expected_first = "One" if index == "1" else "First recovered"
                self.assertEqual(read_srt(str(path))[0][2], expected_first)
                return ({"1": "First recovered", "2": OCR_REVIEW_MARKER,
                         "3": "Third recovered"}[index], False)

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs._ocr_segment_with_retry", side_effect=recognize):
                with self.assertRaises(SystemExit) as exit_error:
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4), (3, 5, 6)],
                                            (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(exit_error.exception.code, 1)
            self.assertEqual([entry[2] for entry in read_srt(str(path))],
                             ["First recovered", "Two", "Third recovered", "Four"])
            self.assertEqual(personal.read_text(encoding="utf-8"), "personal edits")
            self.assertEqual(load_caption_crop(root, path, 1).read_bytes(), b"crop1")
            self.assertIsNone(load_caption_crop(root, path, 2))
            self.assertEqual(load_caption_crop(root, path, 3).read_bytes(), b"crop3")

    def test_multiple_cues_reject_external_edit_before_commit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episode.srt"
            original = b"1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
            path.write_bytes(original)
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(original).hexdigest(),
                video="video.mp4", metadata_dir=None, consensus_frames=1, engine="tesseract",
                openai_model="gpt-4o", language="en", llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, _index, _count):
                frame = Path(folder) / "frame.png"
                frame.write_bytes(b"crop")
                return [str(frame)]

            def recognize(*_args, **_kwargs):
                path.write_bytes(b"external edit")
                return "Recovered", False

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs._ocr_segment_with_retry", side_effect=recognize):
                with self.assertRaisesRegex(ValueError, "changed"):
                    reprocess_selected_cues(args, [(1, 1, 2)], (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(path.read_bytes(), b"external edit")

    def test_completed_cue_remains_saved_if_processing_is_interrupted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episode.srt"
            original = (
                b"1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                b"2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            )
            path.write_bytes(original)
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(original).hexdigest(),
                video="video.mp4", metadata_dir=None, consensus_frames=1, engine="tesseract",
                openai_model="gpt-4o", language="en", llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, index, _count):
                frame = Path(folder) / f"frame{index}.png"
                frame.write_bytes(b"crop")
                return [str(frame)]

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs._ocr_segment_with_retry",
                          side_effect=[("Recovered", False), KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4)], (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual([entry[2] for entry in read_srt(str(path))], ["Recovered", "Two"])

    def test_external_edit_after_commit_is_not_accepted_as_our_next_checkpoint(self):
        import subtitle_editor_io

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episode.srt"
            original = (
                b"1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                b"2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            )
            external = original.replace(b"One", b"External edit")
            path.write_bytes(original)
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(original).hexdigest(),
                video="video.mp4", metadata_dir=None, consensus_frames=1, engine="tesseract",
                openai_model="gpt-4o", language="en", llm_correct=False, reocr_flagged=False,
            )
            read_document = subtitle_editor_io.read_document

            def external_edit_before_read(saved_path):
                path.write_bytes(external)
                return read_document(saved_path)

            def frames(_video, _start, _end, _crop, folder, index, _count):
                frame = Path(folder) / f"frame{index}.png"
                frame.write_bytes(b"crop")
                return [str(frame)]

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs._ocr_segment_with_retry", return_value=("Recovered", False)), \
                    patch("subtitle_editor_io.read_document", side_effect=external_edit_before_read):
                with self.assertRaisesRegex(ValueError, "changed"):
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4)], (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(path.read_bytes(), external)

    def test_multiple_cues_save_completed_results_when_ocr_runs_out_of_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "episode.srt"
            video = root / "episode.mp4"
            video.touch()
            personal = root / "episode_my.srt"
            personal.write_text("personal edits", encoding="utf-8")
            original = (
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
                "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n"
            )
            path.write_text(original, encoding="utf-8")
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                video=str(video), metadata_dir=str(root / "metadata"), consensus_frames=1,
                engine="surya", openai_model="gpt-4o", language="en",
                llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, index, _count):
                frame = Path(folder) / f"frame{index}.png"
                frame.write_bytes(f"crop{index}".encode())
                return [str(frame)]

            output = io.StringIO()
            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames) as capture, \
                    patch("extract_subs.ocr_with_review",
                          side_effect=["Recovered", RuntimeError("DefaultCPUAllocator: not enough memory")]), \
                    redirect_stdout(output):
                with self.assertRaises(SystemExit) as exit_error:
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4), (3, 5, 6)],
                                            (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(exit_error.exception.code, 1)
            self.assertEqual(capture.call_count, 2)
            self.assertEqual([entry[2] for entry in read_srt(str(path))], ["Recovered", "Two", "Three"])
            self.assertEqual(personal.read_text(encoding="utf-8"), "personal edits")
            self.assertEqual(load_caption_crop(root, path, 1).read_bytes(), b"crop1")
            self.assertIsNone(load_caption_crop(root, path, 2))
            self.assertIn("Unchanged captions: 2, 3", output.getvalue())
            self.assertIn("memory", output.getvalue().lower())

    def test_selected_surya_cue_limits_recognition_batch_size(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "episode.srt"
            path.write_text("1\n00:00:01,000 --> 00:00:02,000\nOriginal\n\n", encoding="utf-8")
            frame = root / "frame.png"
            Image.new("RGB", (20, 10), "white").save(frame)
            prep = root / "prepared.png"
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                cue_index=1, cue_start=1.0, cue_end=2.0, video="video.mp4",
                consensus_frames=1, engine="surya", openai_model="gpt-4o",
                language="en", llm_correct=False, reocr_flagged=False, metadata_dir=None,
            )
            result = [SimpleNamespace(text_lines=[SimpleNamespace(text="Recovered caption", confidence=0.99)])]

            def prepare(*_args, **_kwargs):
                Image.new("RGB", (20, 10), "white").save(prep)
                return str(prep)

            with patch("reocr_flagged.extract_consensus_frames", return_value=[str(frame)]), \
                    patch("extract_subs.preprocess_for_vision", side_effect=prepare), \
                    patch("extract_subs._get_surya_predictors") as predictors:
                recognizer = unittest.mock.Mock(return_value=result)
                predictors.return_value = (recognizer, object())
                reprocess_single_cue(args, (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(recognizer.call_args.kwargs["recognition_batch_size"], 1)
            self.assertEqual(read_srt(str(path))[0][2], "Recovered caption")

    def test_memory_failure_does_not_overwrite_concurrent_subtitle_edit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episode.srt"
            original = (
                b"1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                b"2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
            )
            path.write_bytes(original)
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(original).hexdigest(),
                video="video.mp4", metadata_dir=None, consensus_frames=1, engine="surya",
                openai_model="gpt-4o", language="en", llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, index, _count):
                frame = Path(folder) / f"frame{index}.png"
                frame.write_bytes(b"crop")
                return [str(frame)]

            def recognize(segment, **_kwargs):
                if Path(segment.mid_frame_path).stem == "frame1":
                    return "Recovered"
                path.write_bytes(b"external edit")
                raise MemoryError()

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs.ocr_with_review", side_effect=recognize):
                with self.assertRaisesRegex(ValueError, "changed"):
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4)], (0, 0, 10, 10), None, "", set(), None)
            self.assertEqual(path.read_bytes(), b"external edit")

    def test_multiple_ass_cues_preserve_inline_formatting_and_continue(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "episode.ass"
            original = (
                "[Script Info]\nTitle: Preserve me\n[Events]\n"
                "Format: Layer, Start, End, Style, Name, Text\n"
                "Dialogue: 1,0:00:01.00,0:00:02.00,Default,Speaker,{\\i1}One{\\i0}\n"
                "Dialogue: 2,0:00:03.00,0:00:04.00,Default,Speaker,Two\n"
            )
            path.write_text(original, encoding="utf-8")
            args = SimpleNamespace(
                output_srt=str(path), expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                video="video.mp4", metadata_dir=None, consensus_frames=1, engine="tesseract",
                openai_model="gpt-4o", language="en", llm_correct=False, reocr_flagged=False,
            )

            def frames(_video, _start, _end, _crop, folder, _index, _count):
                frame = Path(folder) / "frame.png"
                frame.write_bytes(b"crop")
                return [str(frame)]

            with patch("reocr_flagged.extract_consensus_frames", side_effect=frames), \
                    patch("extract_subs._ocr_segment_with_retry", return_value=("Recovered", False)):
                with self.assertRaises(SystemExit) as exit_error:
                    reprocess_selected_cues(args, [(1, 1, 2), (2, 3, 4)], (0, 0, 10, 10),
                                            None, "", set(), None)
            self.assertEqual(exit_error.exception.code, 1)
            result = path.read_text(encoding="utf-8")
            self.assertIn("Title: Preserve me", result)
            self.assertIn("Default,Speaker,{\\i1}One{\\i0}", result)
            self.assertIn("Dialogue: 2,0:00:03.00,0:00:04.00,Default,Speaker,Recovered", result)

    def test_extracted_ocr_frames_are_always_retained(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "Episode.mp4")
            output_path = os.path.join(temp_dir, "Episode_v001.srt")
            frames_dir = os.path.join(temp_dir, "_frames_tmp_Episode")

            def create_frames(_video, path, *_args, **_kwargs):
                os.makedirs(path)

            with patch(
                "sys.argv",
                ["extract_subs.py", video_path, output_path],
            ), patch(
                "extract_subs.extract_frames",
                side_effect=create_frames,
            ), patch(
                "extract_subs.find_segments",
                return_value=[],
            ):
                main()

            self.assertTrue(os.path.isdir(frames_dir))

    def test_range_checkpoints_capture_each_ocr_and_llm_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "processed.srt")
            segments = [Segment(0, 4, "first.png"), Segment(10, 14, "second.png")]
            stdout = io.StringIO()
            with patch("sys.argv", [
                "extract_subs.py", os.path.join(temp_dir, "Episode.mp4"), output_path,
                "--notify-checkpoints", "--llm-correct",
            ]), patch("extract_subs.extract_frames"), \
                    patch("extract_subs.find_segments", return_value=segments), \
                    patch("extract_subs._ocr_segment_with_retry", side_effect=[("First", False), ("Second", False)]), \
                    patch("extract_subs.llm_correct_text", side_effect=lambda text, *_args, **_kwargs: "Fixed " + text), \
                    redirect_stdout(stdout):
                main()
            checkpoints = [
                Path(temp_dir) / line.split(" ", 1)[1]
                for line in stdout.getvalue().splitlines()
                if line.startswith("ZIMBO_RANGE_CHECKPOINT ")
            ]
            self.assertEqual(len(checkpoints), 5)
            self.assertEqual(
                [[entry[2] for entry in read_srt(path)] for path in checkpoints],
                [
                    ["First"], ["First", "Second"], ["First", "Second"],
                    ["Fixed First", "Second"], ["Fixed First", "Fixed Second"],
                ],
            )

    def test_flagged_reocr_publishes_each_correction_when_requested(self):
        import reocr_flagged

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "processed.srt"
            output_path.write_text(
                f"1\n00:00:01,000 --> 00:00:02,000\n{OCR_REVIEW_MARKER}\n\n"
                f"2\n00:00:03,000 --> 00:00:04,000\n{OCR_REVIEW_MARKER}\n\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with patch("sys.argv", [
                "reocr_flagged.py", "Episode.mp4", str(output_path), "--crop", "0,0,10,10",
                "--language", "en", "--notify-checkpoints",
            ]), patch("reocr_flagged.extract_consensus_frames", return_value=["frame.png"]), \
                    patch("reocr_flagged.ocr_openai", side_effect=["First fixed", "Second fixed"]), \
                    patch("reocr_flagged._has_selected_language", return_value=True), \
                    patch("reocr_flagged._looks_garbled", return_value=False), redirect_stdout(stdout):
                reocr_flagged.main()
            checkpoints = [
                Path(temp_dir) / line.split(" ", 1)[1]
                for line in stdout.getvalue().splitlines()
                if line.startswith("ZIMBO_RANGE_CHECKPOINT ")
            ]
            self.assertEqual(
                [[entry[2] for entry in read_srt(path)] for path in checkpoints],
                [["First fixed", OCR_REVIEW_MARKER], ["First fixed", "Second fixed"]],
            )

    def test_training_datasets_strip_rtl_controls_and_skip_uncertain_cues(self):
        import build_learn_dataset
        import build_training_dataset
        import reocr_flagged

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            subtitle = root / "Episode_learn.srt"
            subtitle.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\n\u202bCorrected\n\n"
                f"2\n00:00:03,000 --> 00:00:04,000\n\u202b{OCR_REVIEW_MARKER}\n\n",
                encoding="utf-8",
            )
            self.assertTrue(reocr_flagged.is_flagged({"text": "\u202b" + OCR_REVIEW_MARKER}))
            frames = root / "training" / "Episode"
            frames.mkdir(parents=True)
            (frames / "one.png").write_bytes(b"one")
            (frames / "two.png").write_bytes(b"two")
            (frames / "manifest.jsonl").write_text(
                "\n".join(json.dumps(item) for item in [
                    {"file_name": "one.png", "index": 1},
                    {"file_name": "two.png", "index": 2},
                ]),
                encoding="utf-8",
            )
            output = root / "dataset"
            included, skipped, _report = build_training_dataset.build_dataset(
                str(root / "training"), {"Episode": str(subtitle)}, str(output),
            )
            self.assertEqual((included, skipped), (1, 1))
            self.assertEqual(json.loads((output / "metadata.jsonl").read_text(encoding="utf-8"))["text"], "Corrected")

            videos, crops = root / "videos", root / "crops"
            videos.mkdir()
            crops.mkdir()
            (videos / "Episode.mp4").touch()
            (crops / "Episode.txt").write_text("0,0,10,10", encoding="utf-8")
            learned = root / "learned"
            with patch("build_learn_dataset.get_video_resolution", return_value=(100, 100)), \
                    patch("build_learn_dataset.run", side_effect=lambda command: Path(command[-1]).write_bytes(b"image")):
                seeded, added, _report = build_learn_dataset.build_dataset([subtitle], videos, crops, learned, [])
            self.assertEqual((seeded, added), (0, 1))
            self.assertEqual(json.loads((learned / "metadata.jsonl").read_text(encoding="utf-8"))["text"], "Corrected")

    def test_fine_tuning_dataset_validator_counts_rows_and_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = os.path.abspath(temp_dir)
            os.makedirs(os.path.join(root, "images"))
            image_path = os.path.join(root, "images", "one.png")
            Image.new("RGB", (696, 90), (0, 0, 0)).save(image_path)
            with open(os.path.join(root, "metadata.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "file_name": "images/one.png",
                    "text": "שלום",
                }, ensure_ascii=False))

            row_count, image_count = validate_dataset(
                __import__("pathlib").Path(root)
            )

        self.assertEqual(row_count, 1)
        self.assertEqual(image_count, 1)

    def test_sampled_color_detects_a_nonwhite_filled_caption(self):
        image = Image.new("RGB", (64, 64), (0, 0, 0))
        ImageDraw.Draw(image).rectangle((20, 20, 43, 43), fill=(35, 170, 230))

        self.assertFalse(np.any(binarize(image)))
        self.assertTrue(np.any(binarize(image, subtitle_color=(35, 170, 230))))

    def test_dark_sample_does_not_turn_the_background_into_text(self):
        image = Image.new("RGB", (64, 64), (0, 0, 0))

        self.assertFalse(np.any(binarize(image, subtitle_color=(0, 0, 0))))

    def test_wrong_language_ocr_output_is_flagged_for_review(self):
        segment = Segment(0, 0, "frame.png")
        with patch("extract_subs.ocr", return_value="and the second of"):
            self.assertEqual(
                ocr_with_review(segment, language="he"),
                OCR_REVIEW_MARKER,
            )

    def test_interactive_review_callback_can_correct_uncertain_ocr(self):
        segment = Segment(0, 0, "frame.png")
        calls = []

        def review(seg, candidate_text, subtitle_color):
            calls.append((seg, candidate_text, subtitle_color))
            return "כפפות!\n-כפפות!"

        with patch("extract_subs.ocr", return_value="and the second of"):
            result = ocr_with_review(
                segment,
                language="he",
                review_callback=review,
            )

        self.assertEqual(result, "כפפות!\n-כפפות!")
        self.assertEqual(calls, [(segment, "and the second of", None)])

    def test_english_mode_keeps_english_ocr_output(self):
        segment = Segment(0, 0, "frame.png")
        with patch("extract_subs.ocr", return_value="and the second of"):
            self.assertEqual(
                ocr_with_review(segment, language="en"),
                "and the second of",
            )

    def test_tesseract_fallback_recovers_foreign_surya_output(self):
        segment = Segment(0, 0, "frame.png")
        readable = "איכס... אתה לא פחית.\nחבל מאוד."
        with patch("extract_subs.ocr", return_value="अध्वाः"), patch(
            "extract_subs._ocr_tesseract_fallback",
            return_value=readable,
        ):
            result = ocr_with_review(segment, engine="surya")

        self.assertEqual(result, readable)

    def test_tesseract_confirms_a_hebrew_confusion_candidate_across_frames(self):
        segment = Segment(
            0, 10, "frame-3.png",
            ["frame-1.png", "frame-2.png", "frame-3.png"],
        )
        surya_text = "איפס... אתה לא פחית\nחבל מאוד."
        with patch("extract_subs.ocr", return_value=surya_text), patch(
            "extract_subs._ocr_tesseract_high_confidence",
            side_effect=["", "איכס... אתה לא פחית.\nחבל"],
        ) as retry:
            result = ocr_with_review(segment, engine="surya")

        self.assertEqual(result, "איכס... אתה לא פחית\nחבל מאוד.")
        self.assertEqual(retry.call_count, 2)

    def test_disagreeing_tesseract_reads_flag_garbled_ocr(self):
        segment = Segment(0, 0, "frame.png")
        garbled = "/ אינט אותו לא טחויוז\nובל גואוז"
        self.assertTrue(_looks_garbled(garbled, language="he"))
        self.assertFalse(_looks_garbled("שלום עולם טחויוז", language="he"))

        with patch("extract_subs.ocr", return_value=garbled), patch(
            "extract_subs.ocr_tesseract", return_value=garbled
        ), patch("extract_subs._ocr_tesseract_high_confidence", return_value=""):
            result = ocr_with_review(segment, engine="surya")

        self.assertEqual(result, OCR_REVIEW_MARKER)

    def test_tesseract_fallback_rejects_conflicting_reads(self):
        with patch(
            "extract_subs.ocr_tesseract",
            return_value="כפפות!\n-כפפות!",
        ), patch(
            "extract_subs._ocr_tesseract_high_confidence",
            return_value="כפפותי",
        ):
            result = _ocr_tesseract_fallback("frame.png", language="he")

        self.assertEqual(result, "")

    def test_tesseract_fallback_accepts_matching_reads(self):
        readable = "כפפות!\n-כפפות!"
        with patch(
            "extract_subs.ocr_tesseract",
            return_value=readable,
        ), patch(
            "extract_subs._ocr_tesseract_high_confidence",
            return_value=readable,
        ):
            result = _ocr_tesseract_fallback("frame.png", language="he")

        self.assertEqual(result, readable)

    def test_consensus_frames_are_spread_across_segment(self):
        with tempfile.TemporaryDirectory() as frames_dir:
            for index in range(5):
                image = Image.new("RGB", (64, 64), (0, 0, 0))
                draw = ImageDraw.Draw(image)
                draw.rectangle((10, 20, 20, 28), fill=(255, 255, 255))
                if index == 2:
                    draw.rectangle((30, 20, 33, 23), fill=(255, 255, 255))
                image.save(os.path.join(frames_dir, f"f_{index:06d}.png"))

            segments = find_segments(frames_dir, fps=5, consensus_frames=3)

        self.assertEqual(len(segments), 1)
        self.assertEqual(
            [os.path.basename(path) for path in segments[0].consensus_frame_paths],
            ["f_000000.png", "f_000002.png", "f_000004.png"],
        )

    def test_resume_loads_srt_and_starts_after_its_last_segment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            srt_path = os.path.join(temp_dir, "partial.srt")
            with open(srt_path, "w", encoding="utf-8") as srt_file:
                srt_file.write(
                    "1\n00:00:00,000 --> 00:00:00,800\nfirst\n\n"
                    "2\n00:00:01,000 --> 00:00:01,800\nsecond\n\n"
                )
            entries = read_srt(srt_path)

        segments = [
            Segment(0, 4, "frame-1.png"),
            Segment(5, 9, "frame-2.png"),
            Segment(10, 14, "frame-3.png"),
        ]
        self.assertEqual(
            _resume_segment_index(entries, segments, fps=5, start_offset=0),
            2,
        )
        with self.assertRaisesRegex(ValueError, "does not uniquely match"):
            _resume_segment_index(
                [(1.9, 2.4, "unmatched")],
                segments,
                fps=5,
                start_offset=0,
            )

    def test_surya_prefers_consensus_over_a_high_confidence_outlier(self):
        readings = [
            ("wrong subtitle", 0.997),
            ("clean subtitle", 0.84),
            ("clean subtitle", 0.86),
        ]
        with patch(
            "extract_subs._ocr_surya_single_with_confidence",
            side_effect=readings,
        ):
            self.assertEqual(
                ocr_surya(["a.png", "b.png", "c.png"]),
                "clean subtitle",
            )

    def test_surya_prefers_usable_reading_within_winning_consensus(self):
        readings = [
            ("מאחר שזהו יומך הראשון בכיתה,\nלא אנזוף בך. אבקש ממך בשקט...", 0.966),
            ("מאחר שזהו יומך הראשון בכיתה,\nלא אנזוף בך. אבקשממקבשקט...", 0.970),
            ("מאחר שזהו יומך ההאשון בכיתה,\nלא אנזוף בך. אבקשממך בשקט...", 0.976),
        ]
        segment = Segment(0, 2, "b", ["a", "b", "c"])
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings), \
                patch("extract_subs._apply_verified_hebrew_confusions", side_effect=lambda text, *_args, **_kwargs: text), \
                patch("extract_subs._ocr_tesseract_fallback", return_value="") as fallback:
            result = ocr_with_review(segment, engine="surya", language="he")
        self.assertEqual(result, readings[0][0])
        fallback.assert_not_called()

    def test_surya_does_not_promote_usable_outlier_over_garbled_consensus(self):
        garbled = "מאחר שזהו יומך ההאשון בכיתה,\nלא אנזוף בך. אבקשממך בשקט..."
        readings = [(garbled, 0.96), (garbled, 0.95), ("זהו משפט אחר לגמרי.", 0.99)]
        segment = Segment(0, 2, "b", ["a", "b", "c"])
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings), \
                patch("extract_subs._apply_verified_hebrew_confusions", side_effect=lambda text, *_args, **_kwargs: text), \
                patch("extract_subs._ocr_tesseract_fallback", return_value=""):
            self.assertEqual(ocr_with_review(segment, engine="surya"), OCR_REVIEW_MARKER)

    def test_surya_keeps_best_reading_if_verified_correction_makes_it_usable(self):
        high = "מאחר שזהו יומך ההאשון בכיתה,\nלא אנזוף בך. אבקשממך בשקט..."
        low = "מאחר שזהו יומך הראשון בכיתה,\nלא אנזוף בך. אבקש ממך בשקט..."
        corrected = low[:-3] + "!"
        readings = [(high, 0.98), (low, 0.96), (high, 0.95)]
        segment = Segment(0, 2, "b", ["a", "b", "c"])
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings), \
                patch("extract_subs._apply_verified_hebrew_confusions", return_value=corrected) as correct:
            self.assertEqual(ocr_with_review(segment, engine="surya"), corrected)
        correct.assert_called_once()

    def test_surya_votes_on_dialogue_separator_without_merging_different_words(self):
        readings = [
            ("תקוע? -כן! כן!", 0.912),
            ("תקוע? =כן! כן!", 0.872),
            ("תקוע? =כן! כן!", 0.859),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "תקוע? -כן! כן!")
        readings = [
            ("תקוע? -כן! כן!", 0.99),
            ("תקוע? =כו! כו!", 0.85),
            ("", 0.0),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "")

    def test_surya_recovers_majority_exclamation_marks_from_a_complete_reading(self):
        readings = [
            ("שותף!\n-שקט! בוא, נצא מכאן.", 0.944),
            ("שותףי\nשקט! בוא, נצא מכאן.", 0.939),
            ("שותף!\nשקטי בוא, נצא מכאן.", 0.967),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings):
            self.assertEqual(ocr_surya(["a", "b", "c"]), readings[0][0])

    def test_surya_exclamation_vote_rejects_word_conflicts_and_unseen_combinations(self):
        conflicts = [
            ("שותף!\n-שקט! בוא, נצא מכאן.", 0.94),
            ("שותףי\nשקט! בוא, נצא מכאן.", 0.93),
            ("שותף!\nשקטי בוא, נלך מכאן.", 0.96),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=conflicts):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "")
        no_complete_reading = [
            ("שותףי\n-שקט! בוא, נצא מכאן!", 0.94),
            ("שותף!\nשקטי בוא, נצא מכאן!", 0.93),
            ("שותף!\nשקט! בוא, נצא מכאןי", 0.96),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=no_complete_reading):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "")

    def test_surya_exclamation_vote_requires_three_reads_and_exclamation_majority(self):
        readings = [
            ("שותף!\n-שקטי", 0.94),
            ("שותףי\nשקט!", 0.93),
            ("שותףי\nשקטי", 0.96),
        ]
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "")
        readings[2] = ("", 0.0)
        with patch("extract_subs._ocr_surya_single_with_confidence", side_effect=readings):
            self.assertEqual(ocr_surya(["a", "b", "c"]), "")

    def test_edge_retry_expands_crop_and_keeps_consensus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = os.path.join(temp_dir, "edge.png")
            image = Image.new("RGB", (100, 50), (0, 0, 0))
            ImageDraw.Draw(image).rectangle((20, 38, 40, 49), fill="white")
            image.save(frame)
            segment = Segment(0, 2, frame, [frame, frame, frame])
            callback = _edge_crop_review_callback(
                "video.mp4", 1.0, 3.0, (10, 20, 100, 50), 3,
                "surya", "model", set(), "he", None, surya_recognition_batch_size=1,
            )
            with patch("extract_subs.get_video_resolution", return_value=(200, 80)), \
                    patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b", "c"]) as extract, \
                    patch("extract_subs.ocr_with_review", return_value="Recovered") as recognize:
                self.assertEqual(callback(segment, "", None), "Recovered")
            self.assertEqual(extract.call_args.args[3], (10, 20, 100, 60))
            self.assertEqual(recognize.call_args.kwargs["surya_recognition_batch_size"], 1)

    def test_edge_retry_requires_three_frames_and_preserves_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = os.path.join(temp_dir, "edge.png")
            image = Image.new("RGB", (100, 50), (0, 0, 0))
            ImageDraw.Draw(image).rectangle((20, 38, 40, 49), fill="white")
            image.save(frame)
            segment = Segment(0, 2, frame, [frame, frame, frame])
            review = unittest.mock.Mock(return_value="Manual correction")
            callback = _edge_crop_review_callback(
                "video.mp4", 1.0, 3.0, (0, 0, 100, 50), 3,
                "surya", "model", set(), "he", review,
            )
            with patch("extract_subs.get_video_resolution", return_value=(200, 100)), \
                    patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b"]), \
                    patch("extract_subs.ocr_with_review") as recognize:
                self.assertEqual(callback(segment, "candidate", None), "Manual correction")
            recognize.assert_not_called()
            review.assert_called_once_with(segment, "candidate", None)

    def test_edge_retry_skips_unclipped_frames_and_preserves_uncertain_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = os.path.join(temp_dir, "unclipped.png")
            Image.new("RGB", (100, 50), "black").save(frame)
            segment = Segment(0, 0, frame, [frame])
            callback = _edge_crop_review_callback(
                "video.mp4", 1.0, 3.0, (0, 0, 100, 50), 3,
                "surya", "model", set(), "he", None,
            )
            with patch("extract_subs.get_video_resolution") as probe:
                self.assertEqual(callback(segment, "", None), OCR_REVIEW_MARKER)
            probe.assert_not_called()

    def test_failed_crop_retry_remains_available_for_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = os.path.join(temp_dir, "edge.png")
            image = Image.new("RGB", (100, 50), (0, 0, 0))
            ImageDraw.Draw(image).rectangle((20, 38, 40, 49), fill="white")
            image.save(frame)
            segment = Segment(0, 2, frame, [frame, frame, frame])
            review = unittest.mock.Mock(return_value="Manual correction")
            callback = _edge_crop_review_callback(
                "video.mp4", 1.0, 3.0, (0, 0, 100, 50), 3,
                "surya", "model", set(), "he", review,
            )
            with patch("extract_subs.get_video_resolution", return_value=(200, 100)), \
                    patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b", "c"]), \
                    patch("extract_subs.ocr_with_review", return_value=OCR_REVIEW_MARKER):
                self.assertEqual(callback(segment, "candidate", None), "Manual correction")
            review.assert_called_once_with(segment, "candidate", None)

    def test_successful_ocr_does_not_invoke_recovery(self):
        recovery = unittest.mock.Mock()
        segment = Segment(0, 0, "frame.png")
        with patch("extract_subs.ocr", return_value="Valid caption"), \
                patch("extract_subs._looks_garbled", return_value=False):
            self.assertEqual(
                ocr_with_review(segment, engine="surya", language="en", review_callback=recovery),
                "Valid caption",
            )
        recovery.assert_not_called()

    def test_crop_recovery_is_not_used_after_ocr_exceptions(self):
        segment = Segment(0, 0, "frame.png")
        review = unittest.mock.Mock(return_value="Manual correction")
        recovery = unittest.mock.Mock()
        with patch("extract_subs.ocr_with_review", side_effect=RuntimeError("OCR failed")):
            text, failed = _ocr_segment_with_retry(
                segment, 1, 1, "surya", "model", set(), None, "he",
                review_callback=review, uncertainty_callback=recovery,
            )
        self.assertEqual((text, failed), ("Manual correction", True))
        recovery.assert_not_called()
        review.assert_called_once_with(segment, "", None)

    def test_batch_uses_edge_retry_for_uncertain_caption(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = os.path.join(temp_dir, "edge.png")
            output = os.path.join(temp_dir, "output.srt")
            image = Image.new("RGB", (100, 50), (0, 0, 0))
            ImageDraw.Draw(image).rectangle((20, 38, 40, 49), fill="white")
            image.save(frame)
            segment = Segment(0, 4, frame, [frame, frame, frame])
            with patch("sys.argv", [
                "extract_subs.py", "video.mp4", output, "--engine", "surya",
                "--language", "en", "--crop", "0,0,100,50",
            ]), patch("extract_subs.extract_frames"), \
                    patch("extract_subs.find_segments", return_value=[segment]), \
                    patch("extract_subs.get_video_resolution", return_value=(200, 100)), \
                    patch("reocr_flagged.extract_consensus_frames", return_value=["a", "b", "c"]) as extract, \
                    patch("extract_subs.ocr", side_effect=["", "Recovered caption"]), \
                    patch("extract_subs._ocr_tesseract_fallback", return_value=""), \
                    patch("extract_subs._looks_garbled", return_value=False):
                main()
            self.assertEqual(extract.call_args.args[1:4], (0.0, 1.0, (0, 0, 100, 66)))
            self.assertEqual(read_srt(output)[0][2], "Recovered caption")

    def test_surya_returns_no_reading_when_frames_disagree(self):
        readings = [
            ("first unrelated reading", 0.99),
            ("second unrelated reading", 0.82),
            ("third unrelated reading", 0.81),
        ]
        with patch(
            "extract_subs._ocr_surya_single_with_confidence",
            side_effect=readings,
        ):
            self.assertEqual(ocr_surya(["a.png", "b.png", "c.png"]), "")

    def test_surya_rejects_one_reading_from_multiple_sampled_frames(self):
        readings = [
            ("", 0.0),
            ("isolated reading", 0.99),
            ("", 0.0),
        ]
        with patch(
            "extract_subs._ocr_surya_single_with_confidence",
            side_effect=readings,
        ):
            self.assertEqual(ocr_surya(["a.png", "b.png", "c.png"]), "")

    def test_openai_returns_no_reading_when_frames_disagree(self):
        readings = [
            "first unrelated reading",
            "second unrelated reading",
            "third unrelated reading",
        ]
        with patch("extract_subs._get_openai_client", return_value=object()), patch(
            "extract_subs.ocr_openai_single", side_effect=readings
        ):
            self.assertEqual(
                ocr_openai(["a.png", "b.png", "c.png"]),
                "",
            )

    def test_openai_rejects_one_reading_from_multiple_sampled_frames(self):
        readings = ["", "isolated reading", ""]
        with patch("extract_subs._get_openai_client", return_value=object()), patch(
            "extract_subs.ocr_openai_single", side_effect=readings
        ):
            self.assertEqual(
                ocr_openai(["a.png", "b.png", "c.png"]),
                "",
            )

    def test_empty_ocr_retries_tesseract_and_recovers_caption(self):
        segment = Segment(0, 0, "frame.png")
        readable = "כפפות!\n-כפפות!"
        with patch("extract_subs.ocr", return_value=""), patch(
            "extract_subs._ocr_tesseract_fallback",
            return_value=readable,
        ) as retry:
            result = ocr_with_review(segment, engine="surya")

        self.assertEqual(result, readable)
        retry.assert_called_once_with(
            "frame.png",
            subtitle_color=None,
            glossary_allowlist=None,
            language="he",
        )

    def test_empty_ocr_after_fallback_is_flagged_for_review(self):
        segment = Segment(0, 0, "frame.png")
        with patch("extract_subs.ocr", return_value=""), patch(
            "extract_subs._ocr_tesseract_fallback", return_value=""
        ):
            self.assertEqual(
                ocr_with_review(segment, engine="surya"),
                OCR_REVIEW_MARKER,
            )

    def test_segment_failure_after_retry_is_preserved_for_review(self):
        segment = Segment(0, 0, "frame.png")
        with patch(
            "extract_subs.ocr_with_review",
            side_effect=RuntimeError("OCR failed"),
        ) as ocr_call:
            text, failed = _ocr_segment_with_retry(
                segment,
                idx=1,
                total=1,
                engine="surya",
                openai_model="gpt-4o",
                glossary_allowlist=None,
                subtitle_color=None,
                language="he",
            )

        self.assertEqual(text, OCR_REVIEW_MARKER)
        self.assertTrue(failed)
        self.assertEqual(ocr_call.call_count, 2)

    def test_out_of_memory_stops_without_marking_later_cues_for_review(self):
        segment = Segment(0, 0, "frame.png")
        for error in (MemoryError(), RuntimeError("DefaultCPUAllocator: not enough memory")):
            with self.subTest(error=type(error).__name__), patch(
                "extract_subs.ocr_with_review", side_effect=error
            ) as ocr_call:
                with self.assertRaisesRegex(RuntimeError, "previous subtitle checkpoint is preserved"):
                    _ocr_segment_with_retry(
                        segment, idx=7, total=100, engine="surya", openai_model="gpt-4o",
                        glossary_allowlist=None, subtitle_color=None, language="he",
                    )
                self.assertEqual(ocr_call.call_count, 1)

    def test_adjacent_unknown_hebrew_words_are_marker_only_after_retry(self):
        segment = Segment(0, 0, "frame.png")
        gibberish = "אוזו. אגזור לווראווז לנו\nו גירזז וו נווזווז: איכס."
        self.assertTrue(_looks_garbled(gibberish, language="he"))

        with patch("extract_subs.ocr", return_value=gibberish), patch(
            "extract_subs.ocr_tesseract", return_value=gibberish
        ) as tesseract, patch(
            "extract_subs._ocr_tesseract_high_confidence", return_value=""
        ):
            result = ocr_with_review(segment, engine="surya")

        self.assertEqual(result, OCR_REVIEW_MARKER)
        tesseract.assert_called_once_with(
            "frame.png", subtitle_color=None, language="he"
        )

    def test_garbled_llm_result_is_replaced_with_marker_only(self):
        with patch("extract_subs._ollama_chat", return_value=""), patch(
            "extract_subs._is_garbled_text", return_value=True
        ):
            result = llm_correct_text(
                "שלום עולם", None, None, "model", "http://localhost:11434"
            )

        self.assertEqual(result, OCR_REVIEW_MARKER)

    def test_llm_can_flag_unrepairable_ocr_for_review(self):
        with patch(
            "extract_subs._ollama_chat",
            return_value=OCR_REVIEW_MARKER,
        ) as chat:
            result = llm_correct_text(
                "אולי תוא יוכל לסדר לר האש",
                "ד\"ר מפלצת עשה עבודה מצוינת",
                "מפלצות כיום",
                "model",
                "http://localhost:11434",
            )

        self.assertEqual(result, OCR_REVIEW_MARKER)
        self.assertIn(OCR_REVIEW_MARKER, chat.call_args.args[2])

    def test_llm_uncertainty_uses_interactive_review_callback(self):
        entries = [(1.0, 2.0, "raw OCR", "frame.png")]
        with tempfile.TemporaryDirectory() as temp_dir:
            output_srt = os.path.join(temp_dir, "review.srt")
            with patch(
                "extract_subs.llm_correct_text",
                return_value=OCR_REVIEW_MARKER,
            ):
                corrected = llm_correct_entries(
                    entries,
                    "model",
                    "http://localhost:11434",
                    output_srt,
                    review_callback=lambda seg, text, color: "fixed caption",
                )

        self.assertEqual(corrected[0][2], "fixed caption")

    def test_hebrew_confusion_candidates_are_sent_to_contextual_correction(self):
        prompts = []
        corrected_lines = iter(
            [
                "ותתכוננו להפחדה של חייכם!",
                "ללילה שהייתי רוצה לשכוח,",
                "איכס... אתה לא פחית.",
                "לא!",
            ]
        )

        def fake_ollama_chat(host, model, prompt):
            prompts.append(prompt)
            return next(corrected_lines)

        with patch("extract_subs._ollama_chat", side_effect=fake_ollama_chat):
            corrected = llm_correct_text(
                "ותתפוננו להפחדה של חייכם!",
                "שלושתכם, תפגשו אותי\nבביוב בעוד 5 דקות",
                "פן. אתפוס אותו עכשיוו",
                "model",
                "http://localhost:11434",
            )
            corrected_next = llm_correct_text(
                "ללילה שהייתי הוצה לשכוח,",
                "טוב. מה שראיתי על המסך\nהחזיר אותי לתקופה אחרת בחיי,",
                "זה קרה לפני שנים רבות אבל\nאני זוכר אותו כאילו זה היה אתמול.",
                "model",
                "http://localhost:11434",
            )
            corrected_ick = llm_correct_text(
                "איפס... אתה לא פחית",
                "תראו מה מצאתי בתוך הכריך שלכם",
                "חבל מאוד.",
                "model",
                "http://localhost:11434",
            )
            corrected_exclamation = llm_correct_text(
                "לאו",
                "אני לא מצליח לראות כלום",
                "סליחה. פנו דרך!",
                "model",
                "http://localhost:11434",
            )

        self.assertEqual(corrected, "ותתכוננו להפחדה של חייכם!")
        self.assertEqual(corrected_next, "ללילה שהייתי רוצה לשכוח,")
        self.assertEqual(corrected_ick, "איכס... אתה לא פחית")
        self.assertEqual(corrected_exclamation, "לא!")
        self.assertIn("ותתפוננו -> ותתכוננו", prompts[0])
        self.assertIn("הוצה -> רוצה", prompts[1])
        self.assertIn("איפס -> איכס", prompts[2])
        self.assertIn("לאו -> לא!", prompts[3])
        self.assertIn("exclamation mark misread as a final ו", prompts[3])


if __name__ == "__main__":
    unittest.main()
