# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path


root = Path(SPECPATH)
runtime_files = [
    "run_batch.py",
    "extract_subs.py",
    "reocr_flagged.py",
    "select_crop.py",
    "build_training_dataset.py",
    "build_training_pairs_from_ass.py",
    "build_learn_dataset.py",
    "fine_tune_surya.py",
    "finetune_surya_local.py",
    "caption_metadata.py",
    "subtitle_editor_io.py",
    "zimbo_version.py",
    "Zimbo_NoText.ico",
    "Zimbo_Transparent.ico",
    "Zimbo_About.png",
]
datas = [(str(root / name), ".") for name in runtime_files]

a = Analysis(
    [str(root / "zimbo_gui.py")],
    pathex=[str(root)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Zimbo",
    icon=str(root / "Zimbo_NoText.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    version=str(root / "windows_version_info.txt"),
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="Zimbo",
)
