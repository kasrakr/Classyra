"""Worker-side import steps: inspect staged files, then register them."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import func, insert, select

from classyra.data_io import fashionpedia, images, synthetic, tabular
from classyra.data_io.errors import ImportProblem
from classyra.data_io.files import extract_zip, fingerprint, sha256_file
from classyra.data_io.mapping import apply_mapping
from classyra.db import models
from classyra.db.base import new_id
from classyra.services import staging

BATCH = 20_000


def inspect(context, payload: dict) -> str:
    folder = Path(payload["folder"])
    session = staging.read_json(folder / "session.json")
    modality = session["modality"]
    (folder / "report.json").unlink(missing_ok=True)
    if modality in ("tabular", "text"):
        report = _inspect_table(context, folder, session, payload)
    elif modality == "image":
        report = _inspect_images(context, folder, session, payload)
    else:
        report = _inspect_fashionpedia(context, folder, payload)
    staging.write_json(folder / "report.json", report)
    return session["id"]


def _inspect_table(context, folder: Path, session: dict, payload: dict) -> dict:
    file = session["files"][0]
    path = staging.upload_path(folder, file)
    context.progress("Validating")
    frame, source, warnings = tabular.read_table(path, path.suffix, payload.get("sheet"))
    context.check_cancelled()
    context.progress("Detecting columns")
    profile = tabular.profile(frame)
    for name in [c["name"] for c in profile["columns"] if c["type"] == "list"]:
        frame[name] = frame[name].map(lambda v: v if isinstance(v, list) else [v] if isinstance(v, str) else None)
    frame.to_parquet(folder / "table.parquet", index=False)
    if profile["duplicate_rows"]:
        warnings.append(f"{profile['duplicate_rows']:,} rows are exact duplicates.")
    if profile["constant_columns"]:
        warnings.append(f"Constant columns: {', '.join(profile['constant_columns'][:8])}.")
    return {"kind": "table", "source": source, "profile": profile, "warnings": warnings, "errors": []}


def _inspect_images(context, folder: Path, session: dict, payload: dict) -> dict:
    files = session["files"]
    limits = payload["limits"]
    if len(files) == 1 and files[0]["name"].lower().endswith(".zip"):
        shutil.rmtree(folder / "extracted", ignore_errors=True)

        def extracted(done, total):
            if done % 25 == 0 or done == total:
                context.check_cancelled()
                context.progress("Extracting archive", done, total, "files")

        context.progress("Reading archive")
        pairs = extract_zip(
            staging.upload_path(folder, files[0]),
            folder / "extracted",
            max_files=limits["max_archive_files"],
            max_bytes=limits["max_archive_expanded_bytes"],
            on_file=extracted,
        )
    else:
        pairs = [(f["name"], staging.upload_path(folder, f)) for f in files]

    def checked(done, total):
        if done % 25 == 0 or done == total:
            context.check_cancelled()
            context.progress("Validating images", done, total, "images")

    result = images.scan(pairs, limits["max_image_pixels"], checked)
    for sample in result["samples"]:
        sample["stored"] = str(sample["stored"].relative_to(folder))
    staging.write_json(folder / "samples.json", result.pop("samples"))
    count = sum(result["class_counts"].values())
    return {"kind": "images", "image_count": count, **result}


def _inspect_fashionpedia(context, folder: Path, payload: dict) -> dict:
    found = fashionpedia.locate(Path(payload["inbox"]))
    if found["state"] != "ready_to_import":
        detail = " ".join(found["problems"]) or f"Missing: {', '.join(found['missing'])}."
        raise ImportProblem(f"Fashionpedia is not ready. {detail}")

    def stage(name, current, total):
        context.check_cancelled()
        context.progress(name, current, total, "items" if total else None)

    instances, info = fashionpedia.parse(found["splits"], stage, payload["limits"]["max_image_pixels"])
    context.progress("Building index")
    rows = [{**i, "segmentation": json.dumps(i["segmentation"])} for i in instances]
    pq.write_table(pa.Table.from_pylist(rows), folder / "instances.parquet")
    manifest = info.pop("manifest")
    staging.write_json(folder / "images_manifest.json", manifest)
    staging.write_json(folder / "fashionpedia.json", info)

    support = Counter(i["category_id"] for i in instances)
    attribute_support = Counter(a for i in instances for a in i["attribute_ids"])
    categories = [
        {
            "external_id": int(k),
            **v,
            "part": fashionpedia.is_part(v),
            "support": support.get(int(k), 0),
        }
        for k, v in info["categories"].items()
    ]
    return {
        "kind": "fashionpedia",
        "warnings": info["warnings"],
        "errors": [],
        "fashionpedia": {
            "annotations": len(instances),
            "images": info["images"],
            "images_checked": info["images_checked"],
            "attribute_count": len(info["attributes"]),
            "attributes_used": len(attribute_support),
            "without_attributes": sum(1 for i in instances if not i["attribute_ids"]),
            "crowd": sum(1 for i in instances if i["iscrowd"]),
            "splits": sorted(found["splits"]),
            "categories": categories,
        },
    }


def fashionpedia_selection(folder: Path, info: dict, config: dict, columns: list[str] | None = None) -> pd.DataFrame:
    """Instances kept under the chosen options."""
    frame = pd.read_parquet(folder / "instances.parquet", columns=columns)
    if not config.get("include_parts"):
        parts = [int(k) for k, v in info["categories"].items() if fashionpedia.is_part(v)]
        frame = frame[~frame["category_id"].isin(parts)]
    if not config.get("include_crowd"):
        frame = frame[~frame["iscrowd"]]
    return frame


# ---- registration ----


def _next_id(session, column) -> int:
    return (session.scalar(select(func.max(column))) or 0) + 1


def _insert(session, table, rows: list[dict]) -> None:
    for start in range(0, len(rows), BATCH):
        session.execute(insert(table), rows[start : start + BATCH])


class Writer:
    """Writes one dataset, its version, sample index and labels in a single transaction."""

    def __init__(self, context, payload: dict, modality: str, source: str, task_type: str | None):
        self.context, self.payload = context, payload
        self.modality, self.source, self.task_type = modality, source, task_type
        self.dataset_id, self.version_id = new_id(), new_id()
        self.folder = Path(payload["dataset_root"]) / self.dataset_id / self.version_id

    def commit(
        self,
        *,
        samples: list[dict],
        fields: list[dict],
        digest: str,
        summary: dict,
        warnings: list[str],
        license_note: str | None = None,
        instances: list[dict] | None = None,
    ) -> str:
        """`fields`: {name, kind, origin, classes: [{name, external_id, supercategory}], labels: [[class index]]}"""
        self.context.check_cancelled()
        size = sum(p.stat().st_size for p in self.folder.rglob("*") if p.is_file())
        schema = [{k: f[k] for k in ("name", "kind", "origin")} | {"classes": f["classes"]} for f in fields]
        staging.write_json(self.folder / "labels.json", schema)
        self.context.progress("Registering dataset")
        with self.context.sessions.begin() as session:
            twin = session.scalar(
                select(models.Dataset.name)
                .join(models.DatasetVersion, models.DatasetVersion.dataset_id == models.Dataset.id)
                .where(models.DatasetVersion.fingerprint == digest)
                .limit(1)
            )
            if twin:
                warnings = [*warnings, f"The same data is already registered as “{twin}”."]
            session.add(
                models.Dataset(
                    id=self.dataset_id,
                    name=self.payload["name"],
                    description=self.payload.get("description") or None,
                    modality=self.modality,
                    source=self.source,
                    task_type=self.task_type,
                )
            )
            session.flush()
            session.add(
                models.DatasetVersion(
                    id=self.version_id,
                    dataset_id=self.dataset_id,
                    number=1,
                    state="ready",
                    fingerprint=digest,
                    sample_count=len(samples),
                    size_bytes=size,
                    storage_path=str(self.folder),
                    license_note=license_note,
                    config_json=self.payload.get("config"),
                    summary_json=summary,
                    warnings_json=warnings,
                )
            )
            session.flush()
            first = _next_id(session, models.Sample.id)
            _insert(
                session,
                models.Sample,
                [
                    {"id": first + i, "version_id": self.version_id, "index": i, **sample}
                    for i, sample in enumerate(samples)
                ],
            )
            class_id = _next_id(session, models.LabelClass.id)
            for field in fields:
                row = models.LabelField(
                    version_id=self.version_id, name=field["name"], kind=field["kind"], origin=field["origin"]
                )
                session.add(row)
                session.flush()
                support = Counter(c for labels in field["labels"] for c in labels)
                _insert(
                    session,
                    models.LabelClass,
                    [
                        {"id": class_id + i, "field_id": row.id, "support": support.get(i, 0), **item}
                        for i, item in enumerate(field["classes"])
                    ],
                )
                _insert(
                    session,
                    models.SampleLabel,
                    [
                        {"sample_id": first + i, "class_id": class_id + c}
                        for i, labels in enumerate(field["labels"])
                        for c in labels
                    ],
                )
                class_id += len(field["classes"])
            if instances:
                _insert(
                    session,
                    models.FashionpediaInstance,
                    [{"sample_id": first + i, **item} for i, item in enumerate(instances)],
                )
        return self.dataset_id


def _single_field(name: str, kind: str, labels: list[list[str]], origin: str) -> dict:
    names = sorted({label for row in labels for label in row})
    index = {label: i for i, label in enumerate(names)}
    return {
        "name": name,
        "kind": kind,
        "origin": origin,
        "classes": [{"name": n, "external_id": None, "supercategory": None} for n in names],
        "labels": [[index[label] for label in row] for row in labels],
    }


def register(context, payload: dict) -> str:
    folder = Path(payload["folder"])
    session = staging.read_json(folder / "session.json")
    report = staging.read_json(folder / "report.json")
    handler = {"tabular": _register_table, "text": _register_table, "image": _register_images}.get(
        session["modality"], _register_fashionpedia
    )
    context.progress("Validating")
    if session["modality"] == "fashionpedia":
        writer = Writer(context, payload, "image", "fashionpedia", payload["config"].get("task_type") or "multiclass")
    else:
        writer = Writer(context, payload, session["modality"], "upload", payload["config"].get("task_type"))
    try:
        writer.folder.mkdir(parents=True)
        dataset_id = handler(context, writer, folder, session, report)
    except BaseException:
        shutil.rmtree(writer.folder.parent, ignore_errors=True)  # staging is untouched, so a retry works
        raise
    staging.remove(folder)
    return dataset_id


def _register_table(context, writer: Writer, folder: Path, session: dict, report: dict) -> str:
    config = writer.payload["config"]
    frame = pd.read_parquet(folder / "table.parquet").astype(object)
    frame = frame.apply(lambda s: s.map(lambda v: list(v) if hasattr(v, "tolist") else v))
    mapping = apply_mapping(frame, session["modality"], config)
    if mapping["errors"]:
        raise ImportProblem(" ".join(mapping["errors"]))
    context.progress("Building index")
    keep = [i for i, labels in enumerate(mapping["labels"]) if labels is not None]
    file = session["files"][0]
    original = staging.upload_path(folder, file)
    (writer.folder / "source").mkdir()
    shutil.copy2(original, writer.folder / "source" / f"source{original.suffix}")
    targets, texts = config["target_columns"], set(config.get("text_columns") or [])
    typed = tabular.typed(frame, report["profile"]["columns"], set(targets) | texts)
    typed.to_parquet(writer.folder / "data.parquet", index=False)

    task = config["task_type"]
    name = targets[0] if len(targets) == 1 else "labels"
    field = _single_field(
        name, "multi" if task == "multilabel" else "single", [mapping["labels"][i] for i in keep], "column"
    )
    digest = fingerprint(
        [(original.suffix, original.stat().st_size, sha256_file(original))],  # content, not the file name
        {"modality": session["modality"], "sheet": report["source"].get("sheet"), "config": config},
    )
    features = [c for c in frame.columns if c not in targets]
    summary = {
        "rows": len(frame),
        "features": len(texts) if session["modality"] == "text" else len(features),
        "columns": report["profile"]["columns"],
        "original_name": file["name"],
        "source": report["source"],
    }
    return writer.commit(
        samples=[{"row_key": i} for i in keep],
        fields=[field],
        digest=digest,
        summary=summary,
        warnings=report["warnings"] + mapping["warnings"],
    )


def _register_images(context, writer: Writer, folder: Path, session: dict, report: dict) -> str:
    if report["errors"]:
        raise ImportProblem(" ".join(report["errors"]))
    found = staging.read_json(folder / "samples.json")
    target = writer.folder / "images"
    target.mkdir()
    samples = []
    for number, item in enumerate(found):
        stored = folder / item["stored"]
        name = f"{number:07d}{stored.suffix}"
        shutil.copy2(stored, target / name)
        if number % 100 == 0:
            context.check_cancelled()
            context.progress("Building index", number, len(found), "images")
        meta = {"original_path": item["rel"], **{k: item[k] for k in ("width", "height", "size", "sha256")}}
        samples.append({"rel_path": f"images/{name}", "source_split": item["split"], "meta_json": meta})
    field = _single_field("class", "single", [[item["label"]] for item in found],
                          "manifest" if report.get("manifest") else "folder")
    task = "binary" if len(field["classes"]) == 2 else "multiclass"
    writer.task_type = task
    digest = fingerprint([(i["rel"], i["size"], i["sha256"]) for i in found], {"modality": "image"})
    summary = {"images": len(found), "original_name": session["files"][0]["name"] if len(session["files"]) == 1 else None}
    return writer.commit(samples=samples, fields=[field], digest=digest, summary=summary, warnings=report["warnings"])


def _register_fashionpedia(context, writer: Writer, folder: Path, session: dict, report: dict) -> str:
    info = staging.read_json(folder / "fashionpedia.json")
    config = writer.payload["config"]
    frame = fashionpedia_selection(folder, info, config)
    if frame.empty:
        raise ImportProblem("No annotations remain with these options.")
    context.progress("Building index")
    category_ids = sorted(int(k) for k in info["categories"] if int(k) in set(frame["category_id"]))
    attribute_ids = sorted(int(k) for k in info["attributes"])
    minimum = int(config.get("min_attribute_support") or 0)
    dropped = 0
    if minimum:
        # Counted on the official training instances only, so that the test images have no say in the labels.
        official = frame[frame["split"] == "train"]
        support = Counter(int(a) for ids in official["attribute_ids"] for a in set(ids))
        kept = [a for a in attribute_ids if support[a] >= minimum]
        dropped, attribute_ids = len(attribute_ids) - len(kept), kept
        if len(kept) < 2:
            raise ImportProblem(f"Fewer than 2 attributes have {minimum:,} training instances. Lower the minimum.")
    category_index = {c: i for i, c in enumerate(category_ids)}
    attribute_index = {a: i for i, a in enumerate(attribute_ids)}

    def classes(kind, ids):
        return [{"external_id": i, **info[kind][str(i)]} for i in ids]

    samples, instances, category_labels, attribute_labels = [], [], [], []
    offset = 0
    with (writer.folder / "segmentations.jsonl").open("wb") as segmentations:
        for number, row in enumerate(frame.to_dict("records")):
            if number % BATCH == 0:
                context.check_cancelled()
                context.progress("Building index", number, len(frame), "annotations")
            line = row["segmentation"].encode("utf-8") + b"\n"
            segmentations.write(line)
            attributes = [int(a) for a in row["attribute_ids"]]
            samples.append(
                {"rel_path": row["file_name"], "group_key": str(row["image_id"]), "source_split": row["split"]}
            )
            license_id = row["license_id"]
            instances.append(
                {
                    "source_split": row["split"],
                    "image_id": int(row["image_id"]),
                    "annotation_id": int(row["annotation_id"]),
                    "category_id": int(row["category_id"]),
                    "attribute_ids_json": attributes,
                    "bbox_json": [float(v) for v in row["bbox"]],
                    "segmentation_ref": f"{offset}:{len(line)}",
                    "iscrowd": bool(row["iscrowd"]),
                    "image_license_id": None if license_id is None or pd.isna(license_id) else int(license_id),
                    "original_url": row["original_url"] if isinstance(row["original_url"], str) else None,
                }
            )
            offset += len(line)
            category_labels.append([category_index[int(row["category_id"])]])
            attribute_labels.append([attribute_index[a] for a in dict.fromkeys(attributes) if a in attribute_index])
    staging.write_json(writer.folder / "ontology.json", info)

    context.progress("Computing fingerprint")
    files = [(Path(p["annotation"]).name, Path(p["annotation"]).stat().st_size, sha256_file(Path(p["annotation"])))
             for p in info["splits"].values()]
    manifest = staging.read_json(folder / "images_manifest.json")
    options = {k: bool(config.get(k)) for k in ("include_parts", "include_crowd")}
    if minimum:
        options["min_attribute_support"] = minimum  # absent when unused, so earlier fingerprints still match
    digest = fingerprint(files + [tuple(m) for m in manifest], {"modality": "fashionpedia", **options})
    fields = [
        {"name": "category", "kind": "single", "origin": "fashionpedia",
         "classes": classes("categories", category_ids), "labels": category_labels},
        {"name": "attributes", "kind": "multi", "origin": "fashionpedia",
         "classes": classes("attributes", attribute_ids), "labels": attribute_labels},
    ]
    summary = {
        "images": len({(i["source_split"], i["image_id"]) for i in instances}),
        "instances": len(instances),
        "without_attributes": sum(1 for a in attribute_labels if not a),
        "source_url": fashionpedia.SOURCE_URL,
        "splits": info["splits"],
        "licenses": info["licenses"],
        "min_attribute_support": minimum,
        "attributes_below_support": dropped,
    }
    return writer.commit(
        samples=samples,
        fields=fields,
        digest=digest,
        summary=summary,
        warnings=report["warnings"],
        license_note=fashionpedia.LICENSE_NOTE,
        instances=instances,
    )


def generate_synthetic(context, payload: dict) -> str:
    params = payload["config"]
    context.progress("Generating data")
    frame = synthetic.generate(**params)
    task = "binary" if params["classes"] == 2 else "multiclass"
    writer = Writer(context, payload, "tabular", "synthetic", task)
    try:
        writer.folder.mkdir(parents=True)
        context.check_cancelled()
        context.progress("Building index")
        frame.to_parquet(writer.folder / "data.parquet", index=False)
        field = _single_field("label", "single", [[v] for v in frame["label"]], "synthetic")
        features = frame.drop(columns="label")
        digest = fingerprint(
            [("features", features.size, _hash(features.to_numpy().tobytes())),
             ("labels", len(frame), _hash("\n".join(frame["label"]).encode()))],
            {"modality": "tabular"},
        )
        summary = {
            "rows": len(frame),
            "features": features.shape[1],
            "columns": tabular.profile(frame.head(2000).astype(str))["columns"],
            "generator": params,
        }
        return writer.commit(
            samples=[{"row_key": i} for i in range(len(frame))],
            fields=[field],
            digest=digest,
            summary=summary,
            warnings=["This data is synthetic. Results on it say nothing about real data."],
        )
    except BaseException:
        shutil.rmtree(writer.folder.parent, ignore_errors=True)
        raise


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
