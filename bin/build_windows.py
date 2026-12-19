"""Build the Windows Zimbo application using the project's Python environment."""

import subprocess
import sys
from pathlib import Path


def update_windows_version_info(root: Path) -> None:
    version_file = root / "zimbo_version.py"
    namespace = {}
    exec(version_file.read_text(encoding="utf-8"), namespace)
    version = namespace["__version__"]
    parts = version.split(".")
    if len(parts) != 3 or any(not part.isdigit() for part in parts):
        raise RuntimeError(f"Application version must use MAJOR.MINOR.PATCH: {version}")
    numbers = ", ".join((*parts, "0"))
    metadata = f'''# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=({numbers}),
    prodvers=({numbers}),
    mask=0x3f,
    flags=0x0,
    OS=0x4,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        "040904B0",
        [
          StringStruct("CompanyName", "Zimbo"),
          StringStruct("FileDescription", "Zimbo Intelligent Subtitle Workstation"),
          StringStruct("FileVersion", "{version}"),
          StringStruct("InternalName", "Zimbo"),
          StringStruct("LegalCopyright", "Copyright (c) 2026"),
          StringStruct("OriginalFilename", "Zimbo.exe"),
          StringStruct("ProductName", "Zimbo"),
          StringStruct("ProductVersion", "{version}"),
        ]
      )
    ]),
    VarFileInfo([VarStruct("Translation", [0x0409, 1200])])
  ]
)
'''
    (root / "windows_version_info.txt").write_text(metadata, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    update_windows_version_info(root)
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
    print(
        f"Built Zimbo from: {root.parent / 'build' / 'Zimbo' / 'Zimbo.exe'}"
    )


if __name__ == "__main__":
    main()
