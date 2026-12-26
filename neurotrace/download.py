"""Size-limited sample downloader for the public PhysioNet CHB-MIT release."""

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import HTTPRedirectHandler, build_opener

from .data import MAX_SUMMARY_BYTES, parse_chb_summary

BASE = "https://physionet.org/files/chbmit/1.0.0"
_MIB = 1024**2


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from the PhysioNet release")


def _open(relative: str):
    return build_opener(_NoRedirect()).open(f"{BASE}/{relative}", timeout=60)


def _checksums() -> dict[str, str]:
    with _open("SHA256SUMS.txt") as response:
        return _parse_checksums(response.read(_MIB + 1))


def read_checksums(path: Path) -> dict[str, str]:
    """Read a trusted local copy of PhysioNet's SHA256SUMS.txt offline."""
    with path.open("rb") as stream:
        return _parse_checksums(stream.read(_MIB + 1))


def _parse_checksums(raw: bytes) -> dict[str, str]:
    """Use release-relative paths only as lookup keys, never as destinations."""
    if len(raw) > _MIB:
        raise ValueError("Unexpected checksum manifest size")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        if len(fields) != 2 or not re.fullmatch("[a-f0-9]{64}", fields[0]):
            raise ValueError("Invalid PhysioNet checksum manifest")
        digest, name = fields
        if name in entries:
            raise ValueError("Duplicate PhysioNet checksum entry")
        entries[name] = digest
    if not entries:
        raise ValueError("Empty PhysioNet checksum manifest")
    return entries


def _expected(path: Path, checksums: dict[str, str]) -> tuple[str, str]:
    relative = f"{path.parent.name}/{path.name}"
    expected = checksums.get(relative)
    if expected is None:
        raise ValueError(f"Missing official checksum for {relative}")
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("Unexpected link in download directory")
    return relative, expected


def verify_local(path: Path, checksums: dict[str, str]) -> None:
    """Verify a regular file without initiating a download or modifying it."""
    relative, expected = _expected(path, checksums)
    if not path.is_file():
        raise FileNotFoundError(f"Missing regular file: {relative}")
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        while block := fp.read(_MIB):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"SHA-256 mismatch for existing {relative}, file left untouched"
        )


def _fetch(path: Path, checksums: dict[str, str], budget: int) -> int:
    """Check existing files or publish a verified download. Return new bytes."""
    if path.exists():
        verify_local(path, checksums)
        return 0

    relative, expected = _expected(path, checksums)
    digest = hashlib.sha256()
    written = 0
    with _open(relative) as response:
        partial = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
        temp = Path(partial.name)
        try:
            with partial:
                while block := response.read(min(_MIB, budget - written + 1)):
                    written += len(block)
                    if written > budget:
                        raise ValueError(f"Download limit reached for {relative}")
                    digest.update(block)
                    partial.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for downloaded {relative}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return written


def download_sample(root: Path, cases: Iterable[str], max_mb: int = 1500) -> None:
    """Fetch one positive and one negative EDF per case, limiting new EDF bytes."""
    if not isinstance(max_mb, int) or max_mb <= 0:
        raise ValueError("--max-mb must be a positive integer")
    cases = tuple(cases)
    if (
        not cases
        or len(cases) != len(set(cases))
        or not all(re.fullmatch(r"chb(?:0[1-9]|1[0-9]|2[0-4])", case) for case in cases)
    ):
        raise ValueError("Specify distinct CHB-MIT case IDs, e.g. chb01")

    root = root.resolve()
    budget = max_mb * _MIB
    checksums = _checksums()
    for case in cases:
        folder = root / case
        if folder.is_symlink() or folder.resolve() != folder:
            raise ValueError("Unexpected link in case directory")
        folder.mkdir(parents=True, exist_ok=True)
        summary = folder / f"{case}-summary.txt"
        _fetch(summary, checksums, MAX_SUMMARY_BYTES)
        if summary.stat().st_size > MAX_SUMMARY_BYTES:
            raise ValueError("Unexpected CHB-MIT summary size")
        items = parse_chb_summary(summary.read_text(encoding="utf-8"), case=case)
        yes = next((f for f, e in items.items() if e), None)
        no = next((f for f, e in items.items() if not e), None)
        if not yes or not no:
            raise ValueError(f"{case}: need both annotated positive and negative files")
        for name in (yes, no):
            budget -= _fetch(folder / name, checksums, budget)
            print(f"Verified SHA-256: {case}/{name}")
