"""Interactive, validated release commit pipeline for Zimbo."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from build_windows import update_windows_version_info
from zimbo_version import __version__


ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"
VERSION_FILE = BIN / "zimbo_version.py"
SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def git(*args: str, capture: bool = False, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        capture_output=capture,
        check=check,
    )
    return result.stdout.strip() if capture else ""


def confirm(message: str, default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"{message} {suffix} ").strip().lower()
    if not answer:
        return default
    return answer in {"y", "yes"}


def next_versions(version: str) -> tuple[str, str, str]:
    match = SEMVER.fullmatch(version)
    if match is None:
        raise ValueError(f"Current version is not valid semantic versioning: {version}")
    major, minor, patch = (int(value) for value in match.groups())
    return (
        f"{major}.{minor}.{patch + 1}",
        f"{major}.{minor + 1}.0",
        f"{major + 1}.0.0",
    )


def choose_version(current: str) -> str:
    patch, minor, major = next_versions(current)
    print(f"\nCurrent version: {current}")
    print(f"  1. Patch  {patch} (default)")
    print(f"  2. Minor  {minor}")
    print(f"  3. Major  {major}")
    while True:
        selected = input("Choose a version or type a custom value [1]: ").strip()
        version = {"": patch, "1": patch, "2": minor, "3": major}.get(selected, selected)
        if SEMVER.fullmatch(version):
            return version
        print("Enter a semantic version using MAJOR.MINOR.PATCH, for example 0.2.0.")


def update_release_info(version: str) -> None:
    previous_commit = git("rev-parse", "--short=12", "HEAD", capture=True)
    previous_date = git("show", "-s", "--format=%cs", "HEAD", capture=True)
    formatted_date = datetime.strptime(previous_date, "%Y-%m-%d").strftime("%d/%m/%Y")
    VERSION_FILE.write_text(
        '"""Authoritative application release information."""\n\n'
        f'__version__ = "{version}"\n'
        f'__commit__ = "{previous_commit}"\n'
        f'__commit_date__ = "{formatted_date}"\n'
        '__github_url__ = "https://github.com/manodory/Zimbo"\n',
        encoding="utf-8",
    )
    update_windows_version_info(BIN)


def show_git_snapshot() -> None:
    print(f"\nBranch: {git('branch', '--show-current', capture=True)}")
    print(
        "Previous commit: "
        f"{git('rev-parse', '--short=12', 'HEAD', capture=True)} "
        f"[{git('show', '-s', '--format=%cs', 'HEAD', capture=True)}]"
    )
    print("\nPending changes:")
    status = git("status", "--short", capture=True)
    print(status or "  (none)")


def fetch_latest() -> None:
    print("\nRefreshing Git branches and tags from origin…")
    git("fetch", "--tags", "origin")
    upstream_result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if upstream_result.returncode != 0:
        print("Warning: this branch has no upstream; remote divergence cannot be checked.")
        return
    ahead, behind = (
        int(value)
        for value in git(
            "rev-list", "--left-right", "--count", "HEAD...@{upstream}", capture=True
        ).split()
    )
    print(f"Remote status: {ahead} ahead, {behind} behind.")
    if behind:
        raise RuntimeError("The branch is behind its upstream. Pull or rebase before releasing.")


def run_validation(python: str) -> None:
    changed_python = [
        path
        for path in BIN.glob("*.py")
        if path.name != "test_gui_launcher.py"
    ]
    commands = [
        ("Python syntax", [python, "-m", "py_compile", *(str(path) for path in changed_python)]),
        (
            "GUI smoke test",
            [python, str(BIN / "zimbo_gui.py"), "--smoke-test"],
        ),
        (
            "Unit tests",
            [python, "-m", "unittest", "discover", "-s", str(BIN), "-p", "test_*.py"],
        ),
        ("Windows build", [python, str(BIN / "build_windows.py")]),
    ]
    environment = os.environ.copy()
    environment["QT_QPA_PLATFORM"] = "offscreen"
    for label, command in commands:
        print(f"\n=== {label} ===")
        subprocess.run(command, cwd=ROOT, env=environment, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Skip refreshing origin before starting the release.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Update version metadata and validate, but do not commit or tag.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not (ROOT / ".git").exists():
        raise RuntimeError(f"Not a Git repository: {ROOT}")
    if not args.no_fetch:
        fetch_latest()
    show_git_snapshot()
    if not git("status", "--porcelain", capture=True):
        raise RuntimeError("There are no pending changes to commit.")

    version = choose_version(__version__)
    tag = f"v{version}"
    if git("tag", "--list", tag, capture=True):
        raise RuntimeError(f"Tag already exists: {tag}")
    update_release_info(version)
    print(
        f"\nPrepared version {version}. The About dialog records "
        f"the previous commit currently at HEAD."
    )
    if not confirm("Run all validation and build checks?", default=True):
        return 1
    run_validation(sys.executable)
    if args.dry_run:
        print(f"\nDry run complete. No commit or tag was created for {tag}.")
        return 0

    default_message = f"Release Zimbo {version}"
    message = input(f"Commit message [{default_message}]: ").strip() or default_message
    if not confirm(
        f"Stage all changes, commit as '{message}', and create tag {tag}?",
        default=False,
    ):
        print("Aborted. No commit or tag was created.")
        return 1
    git("add", "-A")
    git(
        "commit",
        "-m",
        message,
        "-m",
        "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>",
    )
    git("tag", "-a", tag, "-m", f"Zimbo {version}")
    print(f"\nCreated commit {git('rev-parse', '--short=12', 'HEAD', capture=True)} and tag {tag}.")
    print(f"Push when ready with: git push origin HEAD {tag}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        print(f"\nRelease pipeline failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
