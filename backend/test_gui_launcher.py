from pathlib import Path
import shutil
import subprocess
import sys


def main() -> int:
    if getattr(sys, "frozen", False):
        project_root = Path(sys.executable).resolve().parent / "backend"
    else:
        project_root = Path(__file__).resolve().parent

    gui_script = project_root / "zimbo_gui.py"
    if not gui_script.is_file():
        print(f"Could not find the GUI source: {gui_script}", file=sys.stderr)
        return 1

    python = project_root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python_on_path = shutil.which("python")
        if python_on_path is None:
            print("Could not find the project Python or a Python executable on PATH.", file=sys.stderr)
            return 1
        python = Path(python_on_path)

    return subprocess.call(
        [str(python), str(gui_script), *sys.argv[1:]],
        cwd=str(project_root),
    )


if __name__ == "__main__":
    raise SystemExit(main())
