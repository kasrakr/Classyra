"""Safe file handling: hashing, archive extraction, path checks.

User file names are metadata only. Files are always stored under generated names,
which also avoids Windows reserved names and path length surprises.
"""

import hashlib
import json
import stat
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from classyra.data_io.errors import ImportProblem

CHUNK = 1024 * 1024
JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(entries: list, extra: dict | None = None) -> str:
    """Stable SHA-256 of a manifest. Entry order does not matter."""
    canonical = json.dumps(
        {"files": sorted([list(entry) for entry in entries]), "extra": extra or {}},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def safe_relative(name: str) -> str:
    """Return `name` as a clean relative POSIX path, or refuse it."""
    if not name or "\x00" in name:
        raise ImportProblem("A file has an empty or invalid name.")
    normal = name.replace("\\", "/")
    path = PurePosixPath(normal)
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        raise ImportProblem(f"Unsafe path refused: {name!r}")
    return str(path)


def is_junk(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path).parts
    return "__MACOSX" in parts or any(p.startswith("._") for p in parts) or parts[-1].lower() in JUNK_NAMES


def extract_zip(
    archive: Path,
    target: Path,
    *,
    max_files: int,
    max_bytes: int,
    on_file: Callable[[int, int], None] | None = None,
) -> list[tuple[str, Path]]:
    """Extract to generated names. Returns (original relative path, stored path)."""
    try:
        source = zipfile.ZipFile(archive)
    except (zipfile.BadZipFile, OSError) as error:
        raise ImportProblem("This file is not a readable ZIP archive.") from error
    with source:
        members = [m for m in source.infolist() if not m.is_dir()]
        if len(members) > max_files:
            raise ImportProblem(f"The archive holds {len(members):,} files; the limit is {max_files:,}.")
        if sum(m.file_size for m in members) > max_bytes:
            raise ImportProblem("The archive is larger when expanded than the configured limit.")
        checked = []
        for member in members:
            rel = safe_relative(member.filename)
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ImportProblem(f"The archive contains a link, which is refused: {rel}")
            if member.flag_bits & 0x1:
                raise ImportProblem("Password-protected archives are not supported.")
            if member.file_size > 10 * CHUNK and member.file_size > 200 * max(member.compress_size, 1):
                raise ImportProblem(f"Suspicious compression ratio, refused: {rel}")
            if not is_junk(rel):
                checked.append((rel, member))

        target.mkdir(parents=True, exist_ok=True)
        stored, written = [], 0
        for number, (rel, member) in enumerate(checked):
            suffix = PurePosixPath(rel).suffix.lower()
            path = target / f"{number:07d}{suffix if suffix[1:].isalnum() and len(suffix) <= 8 else ''}"
            try:
                with source.open(member) as reader, path.open("wb") as writer:
                    while chunk := reader.read(CHUNK):
                        written += len(chunk)
                        if written > max_bytes:  # headers can lie about sizes
                            raise ImportProblem("The archive is larger when expanded than the configured limit.")
                        writer.write(chunk)
            except (zipfile.BadZipFile, NotImplementedError) as error:
                raise ImportProblem(f"The archive is damaged or uses unsupported compression: {rel}") from error
            stored.append((rel, path))
            if on_file:
                on_file(number + 1, len(checked))
    return stored
