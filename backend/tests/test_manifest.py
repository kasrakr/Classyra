import pytest

from classyra.data_io import images
from classyra.data_io.errors import ImportProblem

from .fixtures import image_bytes


def files(tmp_path, manifest: str, names=("pics/a.png", "pics/b.png", "pics/c.png"), at="manifest.csv"):
    pairs = []
    for number, name in enumerate(names):
        path = tmp_path / f"{number}.png"
        path.write_bytes(image_bytes((number * 60, 10, 10)))
        pairs.append((name, path))
    table = tmp_path / "m.csv"
    table.write_text(manifest, encoding="utf-8-sig")
    return [*pairs, (at, table)]


def test_manifest_gives_labels_and_splits(tmp_path):
    text = "File,Label,split\npics/a.png,گربه,train\nb.png,dog,val\npics\\c.png,dog,test\n../../etc/passwd,x,train\n"
    result = images.scan(files(tmp_path, text), 10**6)
    assert result["manifest"] == "manifest.csv" and result["class_counts"] == {"dog": 2, "گربه": 1}
    assert [s["split"] for s in result["samples"]] == ["train", "val", "test"]
    assert any("ignored: 1" in w for w in result["warnings"]) and not result["errors"]


def test_manifest_paths_are_relative_to_its_folder_and_gaps_are_reported(tmp_path):
    result = images.scan(files(tmp_path, "filename,class\na.png,x\nb.png,y\n", at="pics/labels.csv"), 10**6)
    assert result["class_counts"] == {"x": 1, "y": 1}
    assert any("without a label in the manifest, left out: 1" in w for w in result["warnings"])


@pytest.mark.parametrize("text", ["name,kind\na.png,x\n", "file,label\na.png,x\na.png,y\n"])
def test_unusable_manifest_is_refused(tmp_path, text):
    with pytest.raises(ImportProblem):
        images.scan(files(tmp_path, text), 10**6)
