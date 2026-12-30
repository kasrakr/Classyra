"""Fashionpedia: COCO-style instance annotations with fine-grained attributes.

Images are read in place from the user's inbox (ZIP or folder); they are never copied.
Detection and segmentation are not tasks here: one annotation is one classification sample.
"""

import io
import json
import zipfile
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path, PurePosixPath

from PIL import Image, ImageChops, ImageDraw

from classyra.data_io.errors import ImportProblem

SPLITS = {
    "train": ("instances_attributes_train2020.json", ("train2020.zip", "train2020", "train")),
    "val": ("instances_attributes_val2020.json", ("val_test2020.zip", "val_test2020", "test")),
}
PART_SUPERCATEGORIES = {"garment parts", "closures", "decorations"}
DECODE_CHECKS = 200

SOURCE_URL = "https://github.com/cvdfoundation/fashionpedia"
LICENSE_NOTE = (
    "Fashionpedia annotations and ontology: CC BY 4.0 (https://fashionpedia.github.io/home/data_license.html). "
    "Fashionpedia does not own the images; their use follows the terms of the source sites. "
    "Classyra does not redistribute them."
)


def locate(inbox: Path) -> dict:
    """Which official files are present. Reads names only."""
    found, missing, problems, splits = [], [], [], {}
    for split, (annotation, sources) in SPLITS.items():
        annotation_path = inbox / annotation
        source = next((inbox / name for name in sources if (inbox / name).exists()), None)
        (found if annotation_path.is_file() else missing).append(annotation)
        if source is None:
            missing.append(sources[0])
        else:
            found.append(source.name)
            if source.is_file() and not zipfile.is_zipfile(source):
                problems.append(f"{source.name} is not a complete ZIP file. Download it again.")
                source = None
        if annotation_path.is_file() and source is not None:
            splits[split] = {"annotation": str(annotation_path), "images": str(source)}
    if problems:
        state = "invalid"
    elif splits:
        state = "ready_to_import"
    else:
        state = "partial" if found else "not_downloaded"
    return {"state": state, "found": found, "missing": missing, "problems": problems, "splits": splits}


@lru_cache(maxsize=4)
def _image_index(source: str, _mtime: float):
    path = Path(source)
    if path.is_file():
        archive = zipfile.ZipFile(path)
        return archive, {PurePosixPath(i.filename).name: i for i in archive.infolist() if not i.is_dir()}
    return None, {p.name: p for p in path.rglob("*") if p.is_file()}


def image_index(source: str):
    return _image_index(source, Path(source).stat().st_mtime)


def read_image(source: str, file_name: str) -> bytes:
    archive, index = image_index(source)
    entry = index.get(PurePosixPath(file_name).name)
    if entry is None:
        raise FileNotFoundError(file_name)
    return archive.read(entry) if archive else entry.read_bytes()


def _by_id(items: list, what: str, file: str) -> dict:
    try:
        result = {item["id"]: item for item in items}
    except (KeyError, TypeError) as error:
        raise ImportProblem(f"{file}: every {what} needs an id.") from error
    if len(result) != len(items):
        raise ImportProblem(f"{file}: duplicate {what} IDs.")
    return result


def parse(
    splits: dict, on_stage: Callable[[str, int | None, int | None], None], max_pixels: int
) -> tuple[list[dict], dict]:
    """Validate the annotation files. Returns (valid instances, description)."""
    instances: list[dict] = []
    categories: dict[int, dict] = {}
    attributes: dict[int, dict] = {}
    excluded: Counter = Counter()
    warnings: list[str] = []
    licenses: dict = {}
    image_total, checked, damaged = 0, 0, []
    manifest = []

    for split, paths in splits.items():
        file = Path(paths["annotation"]).name
        on_stage(f"Reading annotations: {file}", None, None)
        try:
            with open(paths["annotation"], "rb") as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ImportProblem(f"{file} is not valid JSON. Download it again.") from error
        if not isinstance(data, dict) or not all(
            isinstance(data.get(k), list) for k in ("images", "annotations", "categories", "attributes")
        ):
            raise ImportProblem(f"{file} lacks the images, annotations, categories or attributes lists.")

        for known, key, what in ((categories, "categories", "category"), (attributes, "attributes", "attribute")):
            for item_id, item in _by_id(data[key], what, file).items():
                if "name" not in item:
                    raise ImportProblem(f"{file}: {what} {item_id} has no name.")
                if item_id in known and known[item_id]["name"] != item["name"]:
                    raise ImportProblem(f"The two annotation files disagree about {what} {item_id}.")
                known[item_id] = {"name": item["name"], "supercategory": item.get("supercategory")}
        images = _by_id(data["images"], "image", file)
        if any("file_name" not in image for image in images.values()):
            raise ImportProblem(f"{file}: every image needs a file_name.")
        _by_id(data["annotations"], "annotation", file)
        licenses.update({str(x.get("id")): x for x in data.get("licenses", [])})

        on_stage("Validating image references", None, None)
        archive, index = image_index(paths["images"])
        used_images = set()
        annotations = data["annotations"]
        for number, ann in enumerate(annotations):
            if number % 20_000 == 0:
                on_stage("Validating annotations", number, len(annotations))
            image = images.get(ann.get("image_id"))
            if image is None:
                excluded["refers to an unknown image"] += 1
                continue
            name = PurePosixPath(image["file_name"]).name
            if name not in index:
                excluded["image file is missing"] += 1
                continue
            if ann.get("category_id") not in categories:
                excluded["unknown category ID"] += 1
                continue
            attribute_ids = ann.get("attribute_ids") or []
            if any(a not in attributes for a in attribute_ids):
                excluded["unknown attribute ID"] += 1
                continue
            box = ann.get("bbox")
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                excluded["no usable bounding box"] += 1
                continue
            x, y, w, h = box
            width, height = image.get("width"), image.get("height")
            if width and height:
                x2, y2 = min(x + w, width), min(y + h, height)
                x, y = max(x, 0), max(y, 0)
                w, h = x2 - x, y2 - y
            if w < 1 or h < 1:
                excluded["empty bounding box"] += 1
                continue
            used_images.add(ann["image_id"])
            instances.append(
                {
                    "split": split,
                    "image_id": int(ann["image_id"]),
                    "annotation_id": int(ann["id"]),
                    "category_id": int(ann["category_id"]),
                    "attribute_ids": [int(a) for a in attribute_ids],
                    "bbox": [float(v) for v in box],
                    "segmentation": ann.get("segmentation"),
                    "iscrowd": bool(ann.get("iscrowd")),
                    "file_name": image["file_name"],
                    "license_id": image.get("license"),
                    "original_url": image.get("original_url"),
                }
            )

        image_total += len(used_images)
        names = sorted({PurePosixPath(images[i]["file_name"]).name for i in used_images})
        for name in names:
            entry = index[name]
            if archive:
                manifest.append((f"{split}/{name}", entry.file_size, f"crc32:{entry.CRC:08x}"))
            else:
                manifest.append((f"{split}/{name}", entry.stat().st_size, "size-only"))
        sample = names[:: max(1, len(names) // (DECODE_CHECKS // len(splits)))][: DECODE_CHECKS // len(splits)]
        for number, name in enumerate(sample, 1):
            on_stage("Checking a sample of images", number, len(sample))
            try:
                with Image.open(io.BytesIO(read_image(paths["images"], name))) as picture:
                    if picture.width * picture.height > max_pixels:
                        raise ValueError("over the pixel limit")
                    picture.load()
            except Exception:
                damaged.append(name)
            checked += 1

    if not instances:
        reasons = ", ".join(f"{reason}: {count:,}" for reason, count in excluded.items())
        raise ImportProblem(f"No usable annotations were found ({reasons or 'the files are empty'}).")
    if excluded:
        warnings.append(
            "Annotations left out: " + ", ".join(f"{n:,} ({reason})" for reason, n in excluded.most_common()) + "."
        )
    if damaged:
        warnings.append(f"{len(damaged)} of {checked} checked images are damaged, for example {damaged[0]}.")
    main = [i for i, c in categories.items() if c["supercategory"] not in PART_SUPERCATEGORIES]
    if len(main) != 27:
        warnings.append(f"Found {len(main)} main apparel categories; the official ontology has 27.")
    if len(splits) < 2:
        warnings.append("Only one annotation file is present, so there is no official held-out set.")
    return instances, {
        "categories": {str(k): v for k, v in categories.items()},
        "attributes": {str(k): v for k, v in attributes.items()},
        "licenses": licenses,
        "images": image_total,
        "images_checked": checked,
        "splits": splits,
        "warnings": warnings,
        "manifest": manifest,
    }


def is_part(category: dict) -> bool:
    return category["supercategory"] in PART_SUPERCATEGORIES


def mask_for(segmentation, size: tuple[int, int]) -> Image.Image | None:
    """Binary mask from polygons or uncompressed RLE. None when the encoding is not supported."""
    width, height = size
    mask = Image.new("L", size, 0)
    if isinstance(segmentation, list):
        draw = ImageDraw.Draw(mask)
        drawn = False
        for polygon in segmentation:
            if isinstance(polygon, list) and len(polygon) >= 6:
                draw.polygon([(polygon[i], polygon[i + 1]) for i in range(0, len(polygon) - 1, 2)], fill=255)
                drawn = True
        return mask if drawn else None
    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle_height, rle_width = segmentation.get("size", [height, width])
        if (rle_width, rle_height) != size:
            return None
        values = bytearray()
        for number, run in enumerate(segmentation["counts"]):
            values += bytes([255 if number % 2 else 0]) * run
        if len(values) != width * height:
            return None
        # RLE is column-major.
        return Image.frombytes("L", (height, width), bytes(values)).transpose(Image.Transpose.TRANSPOSE)
    return None


def crop(data: bytes, bbox: list[float], segmentation=None, masked: bool = False, padding: float = 0.05) -> Image.Image:
    with Image.open(io.BytesIO(data)) as source:
        image = source.convert("RGB")
    if masked:
        mask = mask_for(segmentation, image.size)
        if mask is None:
            raise ValueError("mask unavailable")
        background = Image.new("RGB", image.size, (128, 128, 128))
        image = Image.composite(image, background, ImageChops.lighter(mask, Image.new("L", image.size, 0)))
    x, y, w, h = bbox
    pad_x, pad_y = w * padding, h * padding
    box = (
        max(0, int(x - pad_x)),
        max(0, int(y - pad_y)),
        min(image.width, int(x + w + pad_x + 0.999)),
        min(image.height, int(y + h + pad_y + 0.999)),
    )
    return image.crop(box)
