import zipfile

import numpy as np
import pandas as pd
import pytest

from classyra.data_io import images, synthetic, tabular
from classyra.data_io.errors import ImportProblem
from classyra.data_io.fashionpedia import mask_for
from classyra.data_io.files import extract_zip, fingerprint, safe_relative
from classyra.data_io.mapping import apply_mapping

from .fixtures import CSV, JSONL, image_bytes, image_zip, xlsx_bytes, zip_bytes


def write(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def test_csv_types_leading_zeros_and_profile(tmp_path):
    frame, source, _ = tabular.read_table(write(tmp_path, "a.csv", CSV), ".csv")
    assert source["delimiter"] == ","
    assert frame["id"].iloc[0] == "000"
    profile = tabular.profile(frame)
    types = {c["name"]: c["type"] for c in profile["columns"]}
    assert types["age"] == "integer" and types["id"] == "categorical" and types["color"] == "categorical"
    assert profile["candidate_labels"][0] == "label"


def test_semicolon_missing_duplicates_constants(tmp_path):
    text = "a;b;a;c\n1;x;;k\n1;x;;k\n2;NA;3;k\n"
    frame, source, warnings = tabular.read_table(write(tmp_path, "b.csv", text), ".csv")
    assert source["delimiter"] == ";" and list(frame.columns) == ["a", "b", "a_2", "c"]
    assert "Duplicate column name" in warnings[0]
    profile = tabular.profile(frame)
    assert profile["duplicate_rows"] == 1 and profile["constant_columns"] == ["b", "a_2", "c"]
    assert profile["columns"][1]["missing"] == 1


def test_xlsx_sheets(tmp_path):
    path = write(tmp_path, "a.xlsx", xlsx_bytes())
    frame, source, _ = tabular.read_table(path, ".xlsx")
    assert source["sheets"] == ["data", "other"] and len(frame) == 12
    with pytest.raises(ImportProblem, match="no data rows"):
        tabular.read_table(path, ".xlsx", "other")


def test_jsonl_json_and_errors(tmp_path):
    frame, _, _ = tabular.read_table(write(tmp_path, "a.jsonl", JSONL), ".jsonl")
    assert tabular.column_type(frame["tags"]) == "list" and tabular.column_type(frame["review"]) == "text"
    frame, _, _ = tabular.read_table(write(tmp_path, "a.json", '[{"t":"x","n":1}]'), ".json")
    assert frame.iloc[0].tolist() == ["x", "1"]
    with pytest.raises(ImportProblem, match="Line 2"):
        tabular.read_table(write(tmp_path, "bad.jsonl", '{"a":1}\nnope\n'), ".jsonl")
    for name, content in [("e.csv", ""), ("x.xls", "x"), ("z.xlsx", "not a workbook")]:
        with pytest.raises(ImportProblem):
            tabular.read_table(write(tmp_path, name, content), "." + name.split(".")[1])


def test_mapping_single_multilabel_and_invalid():
    frame = pd.DataFrame({"f": list("abcdef"), "y": ["p", "q", "p", "q", None, "p"],
                          "m": ["a|b", "a", "b", "a", "b", "a"], "i": ["1", "0", "1", "0", "1", "0"],
                          "j": ["0", "1", "1", "1", "0", "0"]}, dtype=object)
    ok = apply_mapping(frame, "tabular", {"task_type": "binary", "target_columns": ["y"]})
    assert ok["distribution"] == {"p": 3, "q": 2} and ok["labeled"] == 5 and not ok["errors"]
    assert "1 rows have no label" in ok["warnings"][0]
    split = apply_mapping(frame, "tabular", {"task_type": "multilabel", "target_columns": ["m"], "delimiter": "|"})
    assert split["labels"][0] == ["a", "b"]
    flags = apply_mapping(frame, "tabular", {"task_type": "multilabel", "target_columns": ["i", "j"]})
    assert flags["labels"][2] == ["i", "j"]

    def errors(modality="tabular", **config):
        return " ".join(apply_mapping(frame, modality, config)["errors"])

    assert "looks like an ID" not in errors(task_type="multiclass", target_columns=["y"])
    assert "exactly 2" in errors(task_type="binary", target_columns=["f"])
    assert "separates" in errors(task_type="multilabel", target_columns=["m"])
    assert "0/1" in errors(task_type="multilabel", target_columns=["y", "i"])
    assert "both the text" in errors("text", task_type="binary", target_columns=["y"], text_columns=["y"])
    ids = pd.DataFrame({"x": ["1"] * 40, "y": [str(i) for i in range(40)]})
    assert "looks like an ID" in " ".join(
        apply_mapping(ids, "tabular", {"task_type": "multiclass", "target_columns": ["y"]})["errors"]
    )


@pytest.mark.parametrize("name", ["../x", "a/../../x", "/etc/passwd", "C:\\x", "..\\x", ""])
def test_unsafe_paths_refused(name):
    with pytest.raises(ImportProblem):
        safe_relative(name)


def extract(tmp_path, data, **limits):
    archive = write(tmp_path, "a.zip", data)
    return extract_zip(archive, tmp_path / "out", **{"max_files": 100, "max_bytes": 10**7, **limits})


def test_archive_safety(tmp_path):
    with pytest.raises(ImportProblem, match="Unsafe path"):
        extract(tmp_path, zip_bytes({"ok.txt": b"1", "../evil.txt": b"x"}))
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out").exists()
    with pytest.raises(ImportProblem, match="limit is 1"):
        extract(tmp_path, zip_bytes({"a": b"1", "b": b"2"}), max_files=1)
    with pytest.raises(ImportProblem, match="expanded"):
        extract(tmp_path, zip_bytes({"a": b"123456"}), max_bytes=3)
    link = zipfile.ZipInfo("link")
    link.external_attr = 0o120777 << 16
    buffer = tmp_path / "l.zip"
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(link, "/etc/passwd")
    with pytest.raises(ImportProblem, match="link"):
        extract_zip(buffer, tmp_path / "o2", max_files=5, max_bytes=100)
    with pytest.raises(ImportProblem, match="not a readable ZIP"):
        extract(tmp_path, b"junk")


def test_stored_names_are_generated(tmp_path):
    stored = extract(tmp_path, zip_bytes({"CON/aux.png": b"1", "d/très long name .png": b"2"}))
    assert [p.name for _, p in stored] == ["0000000.png", "0000001.png"]


def test_image_folder_detection(tmp_path):
    result = images.scan(extract(tmp_path, image_zip()), 10**6)
    assert result["class_counts"] == {"cat": 4, "dog": 3} and not result["errors"]
    text = " ".join(result["warnings"])
    assert "Damaged" in text and "not images" in text
    assert str(tmp_path) not in text
    split = images.scan(extract(tmp_path, zip_bytes(
        {f"{s}/{c}/1.png": image_bytes((i, 0, 0)) for i, (s, c) in enumerate(
            [("train", "a"), ("train", "b"), ("val", "a")])})), 10**6)
    assert {(s["split"], s["label"]) for s in split["samples"]} == {("train", "a"), ("train", "b"), ("val", "a")}
    one = images.scan(extract(tmp_path, zip_bytes({"only/1.png": image_bytes((1, 1, 1))})), 10**6)
    assert "at least 2" in one["errors"][0]


def test_fingerprint_is_stable_and_sensitive():
    a, b = ("a.csv", 3, "x"), ("b.csv", 4, "y")
    assert fingerprint([a, b], {"k": 1}) == fingerprint([b, a], {"k": 1})
    assert fingerprint([a, b]) != fingerprint([a, ("b.csv", 4, "z")])
    assert fingerprint([a], {"k": 1}) != fingerprint([a], {"k": 2})


def test_synthetic_is_seeded_and_weighted():
    args = dict(samples=100, features=4, classes=3, separation=2, noise=1, weights=[6, 3, 1], distribution="mixture")
    first, again, other = (synthetic.generate(seed=s, **args) for s in (1, 1, 2))
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)
    assert first["label"].value_counts().sort_index().tolist() == synthetic.class_counts(100, 3, [6, 3, 1])
    assert sum(synthetic.class_counts(10, 3, [1000, 1, 1])) == 10 and min(synthetic.class_counts(10, 3, [1000, 1, 1])) == 1
    assert np.isfinite(first.drop(columns="label").to_numpy()).all()


def test_masks():
    assert mask_for([[0, 0, 4, 0, 4, 4, 0, 4]], (10, 10)).getbbox() == (0, 0, 5, 5)
    # Column-major: the first 2 pixels of the first column are set.
    mask = mask_for({"size": [3, 2], "counts": [0, 2, 4]}, (2, 3))
    assert [mask.getpixel((0, y)) for y in range(3)] == [255, 255, 0] and mask.getpixel((1, 0)) == 0
    assert mask_for({"size": [3, 2], "counts": "compressed"}, (2, 3)) is None


def test_parquet_keeps_integers_lists_and_gaps(tmp_path):
    import pyarrow as pa
    from pyarrow import parquet

    path = tmp_path / "data.parquet"
    parquet.write_table(pa.table({"id": [1, None, 3], "tags": [["a"], [], ["a", "b"]], "ok": [True, False, True]}), path)
    frame, source, _ = tabular.read_table(path, ".parquet")
    assert source["format"] == "parquet"
    assert frame["id"].dropna().tolist() == ["1", "3"]
    assert frame["tags"].tolist()[2] == ["a", "b"]
    assert frame["ok"].tolist() == ["true", "false", "true"]
