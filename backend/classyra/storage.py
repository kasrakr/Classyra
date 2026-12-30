"""Disk space: refuse work that clearly will not fit, and say what happened when a write fails anyway."""

import errno
import shutil
from pathlib import Path

from classyra.errors import AppError

FULL = "The disk is full. Free some space, then try again."


def size_text(value: int) -> str:
    return f"{value / 1024**3:.1f} GiB" if value >= 1024**3 else f"{value / 1024**2:.0f} MiB"


def require_space(folder: Path, needed: int, keep_free: int) -> None:
    """Raises unless `needed` bytes fit on the folder's disk and `keep_free` bytes remain afterwards."""
    existing = next(p for p in (folder, *folder.parents) if p.exists())
    free = shutil.disk_usage(existing).free
    if free - needed < keep_free:
        raise AppError(507, "disk_full", f"Not enough disk space: {size_text(free)} free, but this needs "
                       f"{size_text(needed)} and Classyra keeps {size_text(keep_free)} in reserve.")


def explain(error: BaseException) -> str | None:
    """A plain sentence for resource failures, or None for anything else."""
    text = str(error).lower()
    if (isinstance(error, OSError) and error.errno == errno.ENOSPC) or "database or disk is full" in text:
        return FULL
    if "out of memory" in text and "cuda" in text:
        return "The graphics card ran out of memory. Use a smaller batch or image size, or train on the CPU."
    if isinstance(error, MemoryError) or "can't allocate memory" in text:
        return "The computer ran out of memory. Set a training row limit, a smaller batch or a smaller representation."
    return None
