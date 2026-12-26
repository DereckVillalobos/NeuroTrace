#!/usr/bin/env python3
"""Redacted release audit. Never prints candidate filenames or matching content."""

from collections.abc import Iterable
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("neurotrace", "studio", "tests", "scripts", ".github")
SKIP = {
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".git",
    "test-results",
    "playwright-report",
    ".ruff_cache",
    ".mypy_cache",
    ".pytest_cache",
    "artifacts",
    "data",
    "private",
}
SAFE_BINARY = {"studio/api/fixtures/autoencoder.nta"}
SECRET = r"(sk-[A-Za-z0-9_-]{20,}|(ghp_|gho_|ghu_|github_pat_)[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|(_authToken|api[_-]?key)[[:space:]]*[:=][[:space:]]*['\"][A-Za-z0-9_-]{12,})"
LOCAL_SECRET = re.compile(SECRET.replace("[[:space:]]", r"\s"), re.IGNORECASE)
TEXT_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".yml", ".yaml", ".toml", ".sh")


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "--no-pager", "-C", str(ROOT), *args],
        capture_output=True,
        check=False,
        env=os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def path_records(result: subprocess.CompletedProcess[bytes]) -> list[str]:
    if result.returncode:
        raise RuntimeError("Git did not complete the audit command")
    return [
        os.fsdecode(item).strip("\n")
        for item in result.stdout.split(b"\0")
        if item.strip(b"\n")
    ]


def restricted(path: str) -> bool:
    if path in SAFE_BINARY:
        return False
    p = PurePosixPath(path.lower())
    name = p.name
    return (
        (any(part in {"data", "private", ".ssh", ".aws"} for part in p.parts))
        or name.endswith(
            (
                ".edf",
                ".bdf",
                ".fif",
                ".tse",
                ".tse_bi",
                ".lbl",
                ".csv",
                ".csv_bi",
                ".npy",
                ".npz",
                ".pt",
                ".pth",
                ".ckpt",
                ".joblib",
                ".safetensors",
                ".pkl",
                ".pem",
                ".key",
                ".nta",
                ".ntae",
                ".ntad",
                ".bundle",
                "-source.tar.gz",
            )
        )
        or name.startswith((".env", "id_rsa", "id_ed25519"))
        or ".tusz" in name
        or name == "manifest.json"
    )


def workspace() -> tuple[int, int]:
    pruned = 0
    candidates = 0
    findings = 0
    for root, dirs, files in os.walk(ROOT, followlinks=False):
        keep = [
            name
            for name in dirs
            if name not in SKIP
            and not name.startswith(".venv")
            and not (Path(root) / name).is_symlink()
        ]
        pruned += len(dirs) - len(keep)
        dirs[:] = keep
        for name in files:
            path = Path(root) / name
            relative = path.relative_to(ROOT).as_posix()
            if restricted(relative):
                candidates += 1
            elif (
                not path.is_symlink()
                and relative.startswith(tuple(p + "/" for p in SOURCE))
                and path.suffix in TEXT_SUFFIXES
                and path.stat().st_size <= 512 * 1024
            ):
                findings += bool(LOCAL_SECRET.search(path.read_text(errors="replace")))
    print(
        f"Workspace: {candidates} paths reserved for review; {pruned} ignored/build/private trees excluded; {findings} source pattern hits."
    )
    return candidates, findings


def git_grep(revisions: Iterable[str], staged: bool = False) -> int:
    paths = [
        f":(glob){root}/**/*{suffix}" for root in SOURCE for suffix in TEXT_SUFFIXES
    ]
    hits = 0
    for revision in revisions:
        flags = ["--cached"] if staged else [revision]
        result = git(
            "grep", "-I", "-l", "-z", "-i", "-E", "-e", SECRET, *flags, "--", *paths
        )
        if result.returncode not in (0, 1) or result.stderr:
            raise RuntimeError("Git source-pattern scan did not complete")
        # Git may include the commit prefix. Only counts are reported.
        hits += len(result.stdout.split(b"\0")) - 1
    return hits


def main() -> int:
    _, hits = workspace()
    repository = git("rev-parse", "--show-toplevel")
    if (
        repository.returncode
        or Path(os.fsdecode(repository.stdout).strip()).resolve() != ROOT
    ):
        print(
            "BLOCKED: Git index, ignored classification and history require a real checkout."
        )
        return 2
    try:
        tracked = path_records(git("ls-files", "-z"))
        ignored = path_records(
            git(
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "--directory",
                "--no-empty-directory",
                "-z",
            )
        )
        history = path_records(
            git("log", "--all", "--format=", "--name-only", "--no-renames", "-z")
        )
        commits = git("rev-list", "--all")
        if commits.returncode or not commits.stdout:
            raise RuntimeError("Git history unavailable")
        revisions = commits.stdout.decode("ascii").splitlines()
        tracked_candidates = sum(restricted(path) for path in tracked)
        historical_candidates = sum(restricted(path) for path in set(history))
        print(
            f"Git: {len(tracked)} tracked paths; {len(ignored)} ignored entries; {len(revisions)} commits."
        )
        print(
            f"Restricted paths: {tracked_candidates} tracked; {historical_candidates} historical."
        )
        if tracked_candidates or historical_candidates:
            print(
                "REVIEW REQUIRED: restricted paths must be classified before a history content scan."
            )
            return 1
        pattern_hits = git_grep([""], staged=True) + git_grep(revisions)
        print(f"Index and historical source pattern hits: {pattern_hits}.")
        return int(bool(hits or pattern_hits))
    except (RuntimeError, OSError, UnicodeError) as error:
        print(f"BLOCKED: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
