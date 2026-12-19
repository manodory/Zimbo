import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from caption_metadata import load_caption_crop, write_caption_crop_mapping
from run_batch import commit_reprocessed_range, run_logged
from subtitle_editor_io import read_document


class RangeCheckpointTests(unittest.TestCase):
    def test_partial_ass_preserves_prefix_overlapping_and_later_cues_and_detects_conflicts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "generated.ass"
            staged = Path(temp_dir) / "processed.ass"
            header = (
                "[Script Info]\nTitle: Preserve me\n"
                "[V4+ Styles]\nFormat: Name, Fontname\nStyle: Custom,Arial\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            )
            target.write_text(
                header
                + "Dialogue: 0,0:00:01.00,0:00:02.00,Custom,Before,0,0,0,,Before\n"
                + "Dialogue: 0,0:00:03.00,0:00:05.00,Custom,Old,0,0,0,,Old spanning cue\n"
                + "Dialogue: 0,0:00:06.00,0:00:07.00,Custom,Later,0,0,0,,Later\n",
                encoding="utf-8",
            )
            document = read_document(target)
            expected_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            staged.write_text(
                header + "Dialogue: 0,0:00:03.00,0:00:04.00,Custom,,0,0,0,,New\n",
                encoding="utf-8",
            )
            count, expected_hash = commit_reprocessed_range(
                target, document, expected_hash, staged, 3.0, partial=True,
            )
            self.assertEqual(count, 1)
            self.assertEqual([e["text"] for e in read_document(target)["entries"]],
                             ["Before", "New", "Old spanning cue", "Later"])
            self.assertIn("Custom,Later", target.read_text(encoding="utf-8"))
            staged.write_text(
                header + "Dialogue: 0,0:00:03.00,0:00:05.00,Custom,,0,0,0,,Updated\n",
                encoding="utf-8",
            )
            _, expected_hash = commit_reprocessed_range(
                target, document, expected_hash, staged, 3.0, partial=True,
            )
            self.assertEqual([e["text"] for e in read_document(target)["entries"]],
                             ["Before", "Updated", "Later"])
            _, expected_hash = commit_reprocessed_range(
                target, document, expected_hash, staged, 3.0,
            )
            self.assertEqual([e["text"] for e in read_document(target)["entries"]],
                             ["Before", "Updated"])
            target.write_text("external edit", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed on disk"):
                commit_reprocessed_range(target, document, expected_hash, staged, 3.0, partial=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "external edit")

    def test_new_target_is_not_overwritten_if_created_externally(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "generated.srt"
            staged = Path(temp_dir) / "processed.srt"
            staged.write_text("1\n00:00:03,000 --> 00:00:04,000\nNew\n\n", encoding="utf-8")
            target.write_text("external edit", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed on disk"):
                commit_reprocessed_range(target, None, None, staged, 3.0, partial=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "external edit")

    def test_new_target_keeps_incremental_results_and_rejects_empty_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "generated.srt"
            staged = Path(temp_dir) / "processed.srt"
            staged.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No captions"):
                commit_reprocessed_range(target, None, None, staged, 3.0, partial=True)
            self.assertFalse(target.exists())
            staged.write_text("1\n00:00:03,000 --> 00:00:04,000\nFirst\n\n", encoding="utf-8")
            _, expected_hash = commit_reprocessed_range(target, None, None, staged, 3.0, partial=True)
            staged.write_text(
                "1\n00:00:03,000 --> 00:00:04,000\nFirst\n\n"
                "2\n00:00:05,000 --> 00:00:06,000\nSecond\n\n", encoding="utf-8",
            )
            commit_reprocessed_range(target, None, expected_hash, staged, 3.0, partial=True)
            self.assertEqual([entry["text"] for entry in read_document(target)["entries"]], ["First", "Second"])

    def test_checkpoint_error_stops_worker_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "unexpected-completion"
            child = (
                "import pathlib,sys,time; "
                "print('ZIMBO_RANGE_CHECKPOINT checkpoint-1.srt',flush=True); "
                "time.sleep(3); pathlib.Path(sys.argv[1]).touch()"
            )

            def reject_checkpoint(_name):
                raise ValueError("external edit detected")

            code = run_logged(
                [sys.executable, "-u", "-c", child, str(marker)],
                Path(temp_dir) / "run.log",
                checkpoint_callback=reject_checkpoint,
            )
            self.assertNotEqual(code, 0)
            self.assertFalse(marker.exists())
            self.assertIn("external edit detected", (Path(temp_dir) / "run.log").read_text(encoding="utf-8"))


@unittest.skipUnless(os.name == "nt", "Windows required for the ffprobe test stub")
class BatchResumeTests(unittest.TestCase):
    def test_range_checkpoint_detects_external_edit_during_processing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scripts, videos, subtitles, crops, tools, logs = [
                root / name for name in ("scripts", "videos", "subtitles", "crops", "tools", "logs")
            ]
            for folder in (scripts, videos, subtitles, crops, tools, logs):
                folder.mkdir()
            source = Path(__file__).parent.resolve()
            shutil.copyfile(source / "run_batch.py", scripts / "run_batch.py")
            (scripts / "extract_subs.py").write_text(
                "import pathlib, shutil, sys, time\n"
                "stage=pathlib.Path(sys.argv[2])\n"
                "stage.write_text('1\\n00:00:03,000 --> 00:00:04,000\\nFirst\\n\\n', encoding='utf-8')\n"
                "checkpoint=stage.parent / 'checkpoint-1.srt'; shutil.copyfile(stage, checkpoint)\n"
                "print('ZIMBO_RANGE_CHECKPOINT ' + checkpoint.name, flush=True)\n"
                "print('WAITING', flush=True); input()\n"
                "stage.write_text('1\\n00:00:03,000 --> 00:00:04,000\\nSecond\\n\\n', encoding='utf-8')\n"
                "checkpoint=stage.parent / 'checkpoint-2.srt'; shutil.copyfile(stage, checkpoint)\n"
                "print('ZIMBO_RANGE_CHECKPOINT ' + checkpoint.name, flush=True)\n"
                "time.sleep(20)\n", encoding="utf-8",
            )
            (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
            (videos / "Episode.mp4").touch()
            (crops / "Episode.txt").write_text("0,0,100,100\n", encoding="utf-8")
            target = subtitles / "Episode_v001.srt"
            target.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nBefore\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nOld\n\n"
                "3\n00:00:05,000 --> 00:00:06,000\nLater\n\n", encoding="utf-8",
            )
            command = [
                sys.executable, "-u", str(scripts / "run_batch.py"), "-VideosFolder", str(videos),
                "-OutputFolder", str(subtitles), "-CropsFolder", str(crops), "-LogsFolder", str(logs),
                "-VideoNames", "|Episode.mp4|", "-PythonExe", sys.executable,
                "-TargetSubtitle", str(target), "-StartAt", "3",
                "-ExpectedHash", hashlib.sha256(target.read_bytes()).hexdigest(),
            ]
            env = dict(os.environ, PYTHONPATH=str(source))
            env["PATH"] = str(tools) + os.pathsep + env["PATH"]
            process = subprocess.Popen(
                command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            )
            try:
                output = ""
                while "WAITING" not in output:
                    line = process.stdout.readline()
                    if not line:
                        self.fail(f"Worker exited before first checkpoint: {output}")
                    output += line
                self.assertEqual([entry["text"] for entry in read_document(target)["entries"]],
                                 ["Before", "First", "Later"])
                target.write_text("external edit", encoding="utf-8")
                remaining, _ = process.communicate("\n", timeout=10)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("changed on disk", output + remaining)
                self.assertEqual(target.read_text(encoding="utf-8"), "external edit")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)

    def test_stopping_batch_terminates_its_child_process(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "child-finished"
            child = (
                "import pathlib,sys,time; time.sleep(2); "
                "pathlib.Path(sys.argv[1]).write_text('still running')"
            )
            parent = (
                "import run_batch,subprocess,sys,time; "
                "run_batch.contain_child_processes(); "
                "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); "
                "print('ready',flush=True); time.sleep(10)"
            )
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", parent, child, str(marker)],
                cwd=str(Path(__file__).parent), stdout=subprocess.PIPE, text=True,
            )
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                process.kill()
                process.wait(timeout=10)
                time.sleep(3)
                self.assertFalse(marker.exists())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                process.stdout.close()

    def test_selected_videos_resume_or_start_new_with_correct_limits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script_dir = root / "scripts"
            videos = root / "videos"
            subtitles = root / "subtitles"
            crops = root / "crops"
            tools = root / "tools"
            logs = root / "logs"
            for folder in (script_dir, videos, subtitles, crops, tools, logs):
                folder.mkdir()
            for dependency in (
                "run_batch.py",
                "caption_metadata.py",
                "subtitle_editor_io.py",
            ):
                shutil.copyfile(
                    Path(__file__).with_name(dependency),
                    script_dir / dependency,
                )
            (script_dir / "extract_subs.py").write_text(
                "import json, pathlib, sys\n"
                "pathlib.Path(sys.argv[2] + '.args.json').write_text("
                "json.dumps(sys.argv[1:]), encoding='utf-8')\n"
                "print('new run')\n",
                encoding="utf-8",
            )
            (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
            for name in ("Resume", "New", "Fresh"):
                (videos / f"{name}.mp4").touch()
                (crops / f"{name}.txt").write_text("0:0:100:100\n", encoding="utf-8")
            for name in ("Resume", "New"):
                (subtitles / f"{name}_v001.srt").write_text("existing", encoding="utf-8")
            (logs / "Resume.log").write_text("previous run\n", encoding="utf-8")
            (logs / "New.log").write_text("previous run\n", encoding="utf-8")
            env = dict(os.environ)
            env["PATH"] = str(tools) + os.pathsep + env["PATH"]
            command = [
                sys.executable, str(script_dir / "run_batch.py"),
                "-VideosFolder", str(videos), "-OutputFolder", str(subtitles),
                "-CropsFolder", str(crops), "-LogsFolder", str(root / "logs"),
                "-VideoNames", "|Resume.mp4|New.mp4|Fresh.mp4|",
                "-ResumeVideoNames", "|Resume.mp4|Fresh.mp4|",
                "-Overwrite", "-LimitSegments", "3", "-PythonExe", sys.executable,
            ]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            def args(name):
                return json.loads((subtitles / f"{name}.srt.args.json").read_text(encoding="utf-8"))

            resumed = args("Resume_v001")
            new = args("New_v002")
            fresh = args("Fresh_v001")
            self.assertIn("--resume", resumed)
            self.assertNotIn("--limit-segments", resumed)
            for entry in (new, fresh):
                self.assertNotIn("--resume", entry)
                self.assertEqual(entry[entry.index("--limit-segments") + 1], "3")
            self.assertEqual((subtitles / "Resume_v001.srt").read_text(), "existing")
            self.assertEqual((subtitles / "New_v001.srt").read_text(), "existing")
            self.assertEqual((logs / "Resume.log").read_text(encoding="utf-8"), "previous run\nnew run\n")
            self.assertEqual((logs / "New.log").read_text(encoding="utf-8"), "new run\n")

            (videos / "Auto.mp4").touch()
            (crops / "Auto.txt").write_text("0:0:100:100\n", encoding="utf-8")
            auto_command = [
                sys.executable, str(script_dir / "run_batch.py"),
                "-VideosFolder", str(videos), "-OutputFolder", str(subtitles),
                "-CropsFolder", str(crops), "-LogsFolder", str(root / "logs"),
                "-VideoNames", "|Auto.mp4|", "-Resume", "-PythonExe", sys.executable,
            ]
            result = subprocess.run(
                auto_command, env=env, capture_output=True, text=True, timeout=60
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("--resume", args("Auto_v001"))

    def test_targeted_range_preserves_prefix_and_handles_failures_and_conflicts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script_dir, videos, subtitles, crops, tools, logs = [
                root / name for name in ("scripts", "videos", "subtitles", "crops", "tools", "logs")
            ]
            for folder in (script_dir, videos, subtitles, crops, tools, logs):
                folder.mkdir()
            shutil.copyfile(Path(__file__).with_name("run_batch.py"), script_dir / "run_batch.py")
            (script_dir / "extract_subs.py").write_text(
                "import json, os, pathlib, sys\n"
                "args=sys.argv[1:]\n"
                "pathlib.Path(__file__).with_name('args.json').write_text(json.dumps(args))\n"
                "target=pathlib.Path(os.environ['TEST_TARGET'])\n"
                "assert target.read_text(encoding='utf-8') == os.environ['TEST_ORIGINAL']\n"
                "if os.environ.get('TEST_MUTATE'): target.write_text('external change', encoding='utf-8')\n"
                "pathlib.Path(args[1]).write_text('1\\n00:00:03,000 --> 00:00:04,000\\nNew\\n\\n2\\n00:00:05,000 --> 00:00:06,000\\nLater\\n\\n', encoding='utf-8')\n"
                "frame=pathlib.Path(args[1]).parent / 'frame.png'; frame.write_bytes(b'new')\n"
                "pathlib.Path(args[args.index('--result-manifest')+1]).write_text(json.dumps("
                "[{'index': 2, 'start': 5, 'end': 6, 'frame': str(frame)}]))\n"
                "sys.exit(int(os.environ.get('TEST_FAIL', '0')))\n",
                encoding="utf-8",
            )
            (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
            (videos / "Episode.mp4").touch()
            (crops / "Episode.txt").write_text("0,0,100,100\n", encoding="utf-8")
            target = subtitles / "Episode_v001.srt"
            personal = subtitles / "Episode_v001_my.srt"
            original = (
                "1\n00:00:01,000 --> 00:00:02,000\nBefore\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nOld\n\n"
            )
            personal.write_text("personal edits", encoding="utf-8")
            env = dict(os.environ)
            env["PATH"] = str(tools) + os.pathsep + env["PATH"]
            env["PYTHONPATH"] = str(Path(__file__).parent.resolve())
            env["TEST_TARGET"] = str(target)
            env["TEST_ORIGINAL"] = original
            target.write_text(original, encoding="utf-8")
            old_frame = root / "old.png"
            old_frame.write_bytes(b'old')
            write_caption_crop_mapping(root / "metadata", target, videos / "Episode.mp4", [(1, 2, "Before", old_frame, 1)])
            command = [
                sys.executable, str(script_dir / "run_batch.py"),
                "-VideosFolder", str(videos), "-OutputFolder", str(subtitles),
                "-CropsFolder", str(crops), "-LogsFolder", str(logs),
                "-VideoNames", "|Episode.mp4|", "-PythonExe", sys.executable,
                "-TargetSubtitle", str(target), "-StartAt", "3.5",
                "-MetadataFolder", str(root / "metadata"),
                "-ExpectedHash", hashlib.sha256(target.read_bytes()).hexdigest(),
            ]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Before", target.read_text(encoding="utf-8"))
            self.assertIn("New", target.read_text(encoding="utf-8"))
            self.assertNotIn("Old", target.read_text(encoding="utf-8"))
            self.assertEqual(load_caption_crop(root, target, 1).read_bytes(), b"old")
            self.assertIsNone(load_caption_crop(root, target, 2))
            self.assertEqual(load_caption_crop(root, target, 3).read_bytes(), b"new")
            arguments = json.loads((script_dir / "args.json").read_text())
            self.assertEqual(arguments[arguments.index("--start") + 1], "3.0")
            self.assertEqual(personal.read_text(encoding="utf-8"), "personal edits")
            for extra, expected in (({"TEST_FAIL": "1"}, original), ({"TEST_MUTATE": "1"}, "external change")):
                target.write_text(original, encoding="utf-8")
                result = subprocess.run(command, env={**env, **extra}, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(target.read_text(encoding="utf-8"), expected)
                self.assertEqual(personal.read_text(encoding="utf-8"), "personal edits")

    def test_selected_captions_run_in_one_worker_and_report_partial_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scripts, videos, subtitles, crops, tools, logs = [
                root / name for name in ("scripts", "videos", "subtitles", "crops", "tools", "logs")
            ]
            for folder in (scripts, videos, subtitles, crops, tools, logs):
                folder.mkdir()
            source = Path(__file__).parent.resolve()
            shutil.copyfile(source / "run_batch.py", scripts / "run_batch.py")
            (scripts / "extract_subs.py").write_text(
                "import os, pathlib, sys\n"
                "sys.path.insert(0, os.environ['ZIMBO_TEST_SOURCE'])\n"
                "import extract_subs, reocr_flagged\n"
                "def frames(video,start,end,crop,folder,index,count):\n"
                " p=pathlib.Path(folder)/('frame%d.png'%index); p.write_bytes(b'crop'); return [str(p)]\n"
                "def ocr(segment,*args,**kwargs):\n"
                " return (extract_subs.OCR_REVIEW_MARKER if 'frame2' in segment.mid_frame_path else 'Recovered', False)\n"
                "reocr_flagged.extract_consensus_frames=frames\n"
                "extract_subs._ocr_segment_with_retry=ocr\n"
                "extract_subs.main()\n", encoding="utf-8",
            )
            (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
            (videos / "Episode.mp4").touch()
            (crops / "Episode.txt").write_text("0,0,100,100\n", encoding="utf-8")
            target = subtitles / "Episode_v001.srt"
            target.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nTwo\n\n"
                "3\n00:00:05,000 --> 00:00:06,000\nThree\n\n", encoding="utf-8"
            )
            personal = subtitles / "Episode_v001_my.srt"
            personal.write_text("personal edits", encoding="utf-8")
            env = dict(os.environ, ZIMBO_TEST_SOURCE=str(source), PYTHONPATH=str(source))
            env["PATH"] = str(tools) + os.pathsep + env["PATH"]
            command = [
                sys.executable, str(scripts / "run_batch.py"), "-VideosFolder", str(videos),
                "-OutputFolder", str(subtitles), "-CropsFolder", str(crops), "-LogsFolder", str(logs),
                "-MetadataFolder", str(root / "metadata"), "-VideoNames", "|Episode.mp4|",
                "-PythonExe", sys.executable, "-Engine", "tesseract", "-Language", "en",
                "-TargetSubtitle", str(target), "-ExpectedHash", hashlib.sha256(target.read_bytes()).hexdigest(),
                "-CueSelection", json.dumps([[1, 1, 2], [2, 3, 4], [3, 5, 6]]),
            ]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unchanged captions: 2", result.stdout)
            from subtitle_editor_io import read_document
            self.assertEqual([entry["text"] for entry in read_document(target)["entries"]],
                             ["Recovered", "Two", "Recovered"])
            self.assertEqual(personal.read_text(encoding="utf-8"), "personal edits")


if __name__ == "__main__":
    unittest.main()
