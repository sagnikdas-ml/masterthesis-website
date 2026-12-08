import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def data_dir():
    candidates = []
    if os.environ.get("THESIS_DATA"):
        candidates.append(Path(os.environ["THESIS_DATA"]))
    candidates += [HERE.parent / "data", HERE.parents[1] / "public/data"]
    for path in candidates:
        if (path / "manifest.json").is_file():
            return path.resolve()
    raise FileNotFoundError("Data not found. Run `python fetch_data.py` or set THESIS_DATA. Checked: "
                            + ", ".join(str(p) for p in candidates))


def manifest():
    return json.loads((data_dir() / "manifest.json").read_text(encoding="utf-8"))


def verify():
    root = data_dir()
    bad = []
    for entry in manifest()["files"]:
        path = root / entry["path"]
        if not path.is_file():
            bad.append((entry["path"], "missing"))
            continue
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != entry["sha256"]:
            bad.append((entry["path"], "checksum mismatch"))
    if bad:
        raise RuntimeError(f"{len(bad)} data files failed verification: {bad[:5]}")
    return len(manifest()["files"])


@lru_cache(maxsize=None)
def _read(relative, columns):
    return pd.read_parquet(data_dir() / relative, columns=list(columns) if columns else None)


def table(relative, columns=None):
    return _read(relative, tuple(columns) if columns else None).copy()


def columns(relative):
    return pq.read_schema(data_dir() / relative).names


def load_json(relative):
    return json.loads((data_dir() / relative).read_text(encoding="utf-8"))


def path(relative):
    return data_dir() / relative


def truth(values):
    mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    return pd.Series(values).astype(str).str.strip().str.lower().map(mapping)


def numeric(frame, columns):
    frame = frame.copy()
    for column in columns:
        frame[column] = pd.to_numeric(frame[column])
    return frame
