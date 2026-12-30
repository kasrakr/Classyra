"""Class-folder image datasets."""

import csv
import hashlib
import warnings as python_warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from PIL import Image

from classyra.data_io.errors import ImportProblem
from classyra.data_io.files import is_junk

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
MANIFEST_NAMES = ("manifest.csv", "labels.csv")
FILE_COLUMNS = ("file", "filename", "path", "image")
LABEL_COLUMNS = ("label", "class")


def check_image(path: Path, max_pixels: int) -> tuple[int, int]:
    """Decode the whole image. Returns its size, or raises with the reason."""
    with python_warnings.catch_warnings():
        python_warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            width, height = image.size
            if width * height > max_pixels:
                raise ValueError(f"{width * height:,} pixels is over the limit")
            image.load()
    return width, height


def _layout(names: list[str]) -> list[tuple[str | None, str | None]]:
    """For each path: (class folder, predefined split). A shared top folder is ignored."""
    parts = [list(PurePosixPath(n).parts) for n in names]
    # Drop wrapper folders that every image shares, but never the class folder itself.
    while parts and all(len(p) > 2 for p in parts) and len({p[0] for p in parts}) == 1:
        if parts[0][0].lower() in SPLIT_NAMES:
            break
        parts = [p[1:] for p in parts]
    splits = parts and all(len(p) > 2 and p[0].lower() in SPLIT_NAMES for p in parts)
    result = []
    for p in parts:
        split = SPLIT_NAMES[p[0].lower()] if splits else None
        rest = p[1:] if splits else p
        result.append((rest[-2] if len(rest) > 1 else None, split))
    return result


def _clean(path: str) -> str:
    return "/".join(p for p in path.strip().replace("\\", "/").split("/") if p not in ("", "."))


def read_manifest(name: str, path: Path, images: list[str]) -> dict:
    """Which label (and split) the manifest gives each uploaded image.

    A row is only ever matched against the names of uploaded images; nothing in it is opened as a path.
    """
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except UnicodeDecodeError as error:
        raise ImportProblem(f"{name} is not UTF-8 text. Save it as “CSV UTF-8”.") from error
    except csv.Error as error:
        raise ImportProblem(f"{name} could not be read as CSV: {error}.") from error
    header = [cell.strip().lower() for cell in rows[0]] if rows else []

    def column(choices: tuple) -> int | None:
        return next((header.index(c) for c in choices if c in header), None)

    file_at, label_at, split_at = column(FILE_COLUMNS), column(LABEL_COLUMNS), column(("split",))
    if file_at is None or label_at is None:
        raise ImportProblem(f"{name} needs a header row with the columns file and label (split is optional).")

    base = str(PurePosixPath(name).parent)
    base = "" if base == "." else base + "/"
    known = set(images)
    by_name: dict[str, list[str]] = {}
    for image in images:
        by_name.setdefault(PurePosixPath(image).name, []).append(image)

    given: dict[str, tuple[str, str | None]] = {}
    missing, unsplit = [], 0
    for row in rows[1:]:
        cells = [c.strip() for c in row] + [""] * len(header)
        wanted, label = _clean(cells[file_at]), cells[label_at][:200]
        if not wanted:
            continue
        found = base + wanted if base + wanted in known else wanted if wanted in known else None
        if found is None and "/" not in wanted and len(by_name.get(wanted, ())) == 1:
            found = by_name[wanted][0]
        if found is None:
            missing.append(wanted)
            continue
        if not label:
            continue
        split = None
        if split_at is not None:
            split = SPLIT_NAMES.get(cells[split_at].lower())
            unsplit += split is None
        if found in given and given[found] != (label, split):
            raise ImportProblem(f"{name} lists {wanted} twice with different labels or splits.")
        given[found] = (label, split)

    warnings = []
    if missing:
        warnings.append(f"Rows naming no uploaded image (or an ambiguous one), ignored: {len(missing):,}, "
                        f"for example {missing[0][:120]}.")
    if unsplit:
        # A partly filled split column cannot describe the parts, so none of it is used.
        warnings.append(f"The split column is not used: {unsplit:,} rows do not say train, val or test.")
        given = {key: (label, None) for key, (label, _) in given.items()}
    return {"given": given, "warnings": warnings}


def scan(
    files: list[tuple[str, Path]], max_pixels: int, on_file: Callable[[int, int], None] | None = None
) -> dict:
    """Validate (relative path, stored path) pairs and group them by class folder."""
    images = sorted(
        (rel, path) for rel, path in files if PurePosixPath(rel).suffix.lower() in IMAGE_EXTENSIONS and not is_junk(rel)
    )
    manifests = sorted(
        ((rel, path) for rel, path in files
         if PurePosixPath(rel).name.lower() in MANIFEST_NAMES and not is_junk(rel)),
        key=lambda item: (len(PurePosixPath(item[0]).parts), MANIFEST_NAMES.index(PurePosixPath(item[0]).name.lower())),
    )
    other = sum(1 for rel, _ in files if not is_junk(rel)) - len(images) - bool(manifests)
    if not images:
        raise ImportProblem("No images were found. Put each class in its own folder, for example cats/1.jpg.")
    manifest = None
    if manifests:
        manifest = read_manifest(*manifests[0], [rel for rel, _ in images])
        layout = [manifest["given"].get(rel, (None, None)) for rel, _ in images]
    else:
        layout = _layout([rel for rel, _ in images])

    samples, corrupt, unlabeled = [], [], 0
    digests: Counter = Counter()
    for number, ((rel, path), (label, split)) in enumerate(zip(images, layout, strict=True), 1):
        if on_file:
            on_file(number, len(images))
        try:
            width, height = check_image(path, max_pixels)
        except Exception as error:
            reason = str(error).replace(str(path), "the file")  # never show where it was stored
            corrupt.append(f"{rel}: {reason}"[:200])
            continue
        if label is None:
            unlabeled += 1
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digests[digest] += 1
        samples.append(
            {
                "rel": rel,
                "stored": path,
                "label": label,
                "split": split,
                "width": width,
                "height": height,
                "size": path.stat().st_size,
                "sha256": digest,
            }
        )

    counts = Counter(s["label"] for s in samples)
    errors, warnings = [], []
    if len(counts) < 2:
        errors.append(
            f"Classification needs at least 2 {'labels' if manifest else 'class folders'} "
            f"with readable images; found {len(counts)}."
        )
    if corrupt:
        warnings.append(f"Damaged or too large images left out: {len(corrupt):,}, for example {corrupt[0]}.")
    if unlabeled:
        where = "without a label in the manifest" if manifest else "outside any class folder"
        warnings.append(f"Images {where}, left out: {unlabeled:,}.")
    if other:
        warnings.append(f"Files that are not images, ignored: {other:,}.")
    duplicates = sum(n - 1 for n in digests.values() if n > 1)
    if duplicates:
        warnings.append(f"Exact copies of another image: {duplicates:,}.")
    if manifest:
        warnings += manifest["warnings"]
    return {
        "manifest": manifests[0][0] if manifest else None,
        "samples": samples,
        "class_counts": dict(counts.most_common()),
        "errors": errors,
        "warnings": warnings,
        "corrupt": corrupt[:50],
    }
