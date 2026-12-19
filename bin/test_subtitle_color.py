import os
import tempfile
import unittest
from unittest.mock import patch
import json

import numpy as np
from PIL import Image, ImageDraw

from extract_subs import (
    OCR_REVIEW_MARKER,
    Segment,
    _ocr_tesseract_fallback,
    _ocr_segment_with_retry,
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
    ocr_with_review,
)
from fine_tune_surya import validate_dataset


class SubtitleColorTests(unittest.TestCase):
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
            side_effect=RuntimeError("out of memory"),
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
