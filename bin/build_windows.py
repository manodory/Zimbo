"""Build the Windows Zimbo application using the project's Python environment."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        if sys.version_info[:2] != (3, 11):
            raise RuntimeError("Python 3.11 is required to create the build environment.")
        subprocess.run([sys.executable, "-m", "venv", str(root / ".venv")], check=True)
    version = subprocess.check_output(
        [str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        text=True,
    ).strip()
    if version != "3.11":
        raise RuntimeError(f"The build environment must use Python 3.11; found {version}.")
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(root / "requirements-gui.txt")], check=True)
    subprocess.run([str(python), "-m", "PyInstaller", "--noconfirm", "--clean",
                    "--distpath", str(root.parent / "build"),
                    "--workpath", str(root / ".pyinstaller-work"),
                    str(root / "Zimbo.spec")], check=True)
    print(f"Built: {root.parent / 'build' / 'Zimbo' / 'Zimbo.exe'}")


if __name__ == "__main__":
    main()
