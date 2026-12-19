import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "Windows required for the ffprobe test stub")
class BatchResumeTests(unittest.TestCase):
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
            for folder in (script_dir, videos, subtitles, crops, tools):
                folder.mkdir()
            shutil.copyfile(Path(__file__).with_name("run_batch.py"), script_dir / "run_batch.py")
            (script_dir / "extract_subs.py").write_text(
                "import json, pathlib, sys\n"
                "pathlib.Path(sys.argv[2] + '.args.json').write_text("
                "json.dumps(sys.argv[1:]), encoding='utf-8')\n",
                encoding="utf-8",
            )
            (tools / "ffprobe.cmd").write_text("@echo 30\n", encoding="ascii")
            for name in ("Resume", "New", "Fresh"):
                (videos / f"{name}.mp4").touch()
                (crops / f"{name}.txt").write_text("0:0:100:100\n", encoding="utf-8")
            for name in ("Resume", "New"):
                (subtitles / f"{name}_v001.srt").write_text("existing", encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
