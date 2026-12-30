"""Unfinished imports live on disk under data/imports/{id} until they are registered."""

import json
import os
import re
import shutil
from pathlib import Path

from classyra.db.base import new_id, utcnow
from classyra.errors import AppError

_ID = re.compile(r"^[0-9a-f-]{36}$")


def directory(data_dir: Path, import_id: str) -> Path:
    if not _ID.match(import_id):
        raise AppError(404, "import_not_found", "No unfinished import has this ID.")
    return data_dir / "imports" / import_id


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def create(data_dir: Path, modality: str, source: str, files: list[dict]) -> dict:
    import_id = new_id()
    folder = directory(data_dir, import_id)
    (folder / "uploads").mkdir(parents=True)
    session = {
        "id": import_id,
        "modality": modality,
        "source": source,
        "files": [{"file_id": i, **f, "received": False} for i, f in enumerate(files)],
        "created_at": utcnow().isoformat(),
        "inspect_task_id": None,
        "register_task_id": None,
    }
    write_json(folder / "session.json", session)
    return session


def load(data_dir: Path, import_id: str) -> tuple[Path, dict]:
    folder = directory(data_dir, import_id)
    try:
        return folder, read_json(folder / "session.json")
    except FileNotFoundError:
        raise AppError(404, "import_not_found", "No unfinished import has this ID.") from None


def upload_path(folder: Path, file: dict) -> Path:
    suffix = Path(file["name"]).suffix.lower()
    safe = suffix if re.match(r"^\.[a-z0-9]{1,8}$", suffix) else ""
    return folder / "uploads" / f"{file['file_id']:07d}{safe}"


def remove(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
