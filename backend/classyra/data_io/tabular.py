"""Read CSV, Excel, Parquet, JSON and JSON Lines, then describe their columns."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import parquet

from classyra.data_io.errors import ImportProblem

MISSING = ["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None"]
TABULAR_EXTENSIONS = [".csv", ".xlsx", ".parquet"]
TEXT_EXTENSIONS = [".csv", ".json", ".jsonl"]


def read_table(path: Path, extension: str, sheet: str | None = None) -> tuple[pd.DataFrame, dict, list[str]]:
    """Every value is read as text first, so IDs such as "007" survive. Returns (frame, source, warnings)."""
    warnings: list[str] = []
    source: dict = {"format": extension.lstrip(".")}
    try:
        if extension == ".csv":
            frame = _read_csv(path, source, warnings)
        elif extension == ".xlsx":
            frame = _read_xlsx(path, sheet, source)
        elif extension == ".parquet":
            frame = _read_parquet(path, warnings)
        elif extension in (".json", ".jsonl"):
            frame = _read_json(path, extension)
        elif extension == ".xls":
            raise ImportProblem("The old .xls format is not supported. Save the sheet as .xlsx or CSV.")
        else:
            raise ImportProblem(f"Unsupported file type: {extension or '(none)'}")
    except ImportProblem:
        raise
    except pd.errors.EmptyDataError as error:
        raise ImportProblem("The file is empty.") from error
    except (pd.errors.ParserError, csv.Error) as error:
        raise ImportProblem(f"The file could not be parsed: {error}") from error
    except Exception as error:
        raise ImportProblem(f"The file could not be read ({type(error).__name__}): {error}") from error
    if frame.empty:
        raise ImportProblem("The file has no data rows.")
    if frame.shape[1] == 0:
        raise ImportProblem("The file has no columns.")
    return frame.reset_index(drop=True), source, warnings


def _unique_names(names: list, warnings: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for position, raw in enumerate(names):
        name = str(raw).strip() if raw is not None and str(raw).strip() else f"column_{position + 1}"
        if name in seen:
            warnings.append(f"Duplicate column name “{name}” was renamed.")
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        seen.setdefault(name, 1)
        result.append(name)
    return result


def _read_csv(path: Path, source: dict, warnings: list[str]) -> pd.DataFrame:
    encoding = "utf-8-sig"
    try:
        with path.open(encoding=encoding) as handle:
            while handle.read(1 << 20):
                pass
    except UnicodeDecodeError:
        encoding = "cp1252"
        warnings.append("The file is not UTF-8; it was read as Windows-1252. Check accented characters.")
    with path.open(encoding=encoding, newline="", errors="replace") as handle:
        sample = handle.read(64 * 1024)
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    source.update(encoding=encoding, delimiter=delimiter)
    with path.open(encoding=encoding, newline="", errors="replace") as handle:
        header = next(csv.reader(handle, delimiter=delimiter), None)
    if not header:
        raise ImportProblem("The file is empty.")
    names = _unique_names(header, warnings)
    frame = pd.read_csv(
        path,
        sep=delimiter,
        encoding=encoding,
        encoding_errors="replace",
        dtype=str,
        keep_default_na=False,
        na_values=MISSING,
        index_col=False,
        names=names,
        skiprows=1,
    )
    return frame


def _read_xlsx(path: Path, sheet: str | None, source: dict) -> pd.DataFrame:
    with pd.ExcelFile(path, engine="openpyxl") as book:
        source["sheets"] = book.sheet_names
        chosen = sheet or book.sheet_names[0]
        if chosen not in book.sheet_names:
            raise ImportProblem(f"The workbook has no sheet named “{chosen}”.")
        source["sheet"] = chosen
        frame = pd.read_excel(book, sheet_name=chosen, dtype=str, keep_default_na=False, na_values=MISSING)
    frame.columns = _unique_names(list(frame.columns), [])
    return frame


def _read_json(path: Path, extension: str) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8-sig")
    if extension == ".jsonl":
        records = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ImportProblem(f"Line {number} is not valid JSON: {error.msg}") from error
    else:
        try:
            records = json.loads(text)
        except json.JSONDecodeError as error:
            raise ImportProblem(f"Not valid JSON at line {error.lineno}: {error.msg}") from error
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ImportProblem("Expected a list of objects (JSON) or one object per line (JSON Lines).")

    names = list(dict.fromkeys(key for record in records for key in record))
    return pd.DataFrame({name: [_cell(record.get(name)) for record in records] for name in names}, dtype=object)


def _cell(value):
    """A typed value from JSON or Parquet, written as the text the other readers would give."""
    if value is None or (isinstance(value, str) and value in MISSING) or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _read_parquet(path: Path, warnings: list[str]) -> pd.DataFrame:
    # Through pyarrow, not pandas: integers with gaps must not turn into "1.0".
    table = parquet.read_table(path)
    names = _unique_names(table.column_names, warnings)
    return pd.DataFrame(
        {name: [_cell(value) for value in column.to_pylist()] for name, column in zip(names, table.columns)}, dtype=object
    )


def _is_list_column(series: pd.Series) -> bool:
    return series.map(lambda v: isinstance(v, list)).any()


def column_type(series: pd.Series) -> str:
    if _is_list_column(series):
        return "list"
    values = series.dropna()
    if values.empty:
        return "empty"
    lowered = set(values.str.lower().unique()[:5])
    if lowered <= {"true", "false", "yes", "no"}:
        return "boolean"
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().all() and not values.str.match(r"^\s*[+-]?0\d").any():
        finite = numbers[np.isfinite(numbers)]
        return "integer" if len(finite) == len(numbers) and (finite % 1 == 0).all() else "float"
    mean_length = values.str.len().mean()
    if mean_length > 40 or (values.nunique() > 0.8 * len(values) and values.str.contains(" ").mean() > 0.5):
        return "text"
    return "categorical"


def profile(frame: pd.DataFrame) -> dict:
    columns, candidates = [], []
    rows = len(frame)
    for name in frame.columns:
        series = frame[name]
        kind = column_type(series)
        values = series.dropna()
        hashable = values.map(lambda v: "\x1f".join(v) if isinstance(v, list) else v)
        unique = int(hashable.nunique())
        column = {
            "name": name,
            "type": kind,
            "missing": int(series.isna().sum()),
            "unique": unique,
            "constant": unique <= 1,
            "examples": [str(v)[:80] for v in hashable.unique()[:3]],
        }
        columns.append(column)
        if not column["constant"] and (
            kind == "list" or (kind in ("categorical", "boolean", "integer") and unique <= max(2, min(100, rows // 2)))
        ):
            candidates.append(name)
    likely = ("label", "target", "class", "category", "y")
    candidates.sort(key=lambda n: (n.lower() not in likely, -list(frame.columns).index(n)))
    hashed = frame.apply(lambda s: s.map(lambda v: "\x1f".join(v) if isinstance(v, list) else v))
    return {
        "rows": rows,
        "columns": columns,
        "duplicate_rows": int(hashed.duplicated().sum()),
        "constant_columns": [c["name"] for c in columns if c["constant"]],
        "candidate_labels": candidates,
        "text_candidates": [c["name"] for c in columns if c["type"] == "text"],
    }


def typed(frame: pd.DataFrame, columns: list[dict], keep_text: set[str]) -> pd.DataFrame:
    """Numeric columns become numbers in Parquet; labels and text stay exactly as written."""
    result = frame.copy()
    for column in columns:
        name, kind = column["name"], column["type"]
        if name in keep_text:
            continue
        if kind == "integer":
            result[name] = pd.to_numeric(result[name]).astype("Int64")
        elif kind == "float":
            result[name] = pd.to_numeric(result[name]).astype("float64")
    return result
