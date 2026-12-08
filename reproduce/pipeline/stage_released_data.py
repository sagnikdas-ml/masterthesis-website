import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from thesis import data


def original_path(source):
    path = source["path"]
    for prefix in ["data/RQ1/", "data/RQ2/", "data/RQ3/"]:
        if path.startswith(prefix):
            path = path[len(prefix):]
            break
    return path[:-3] if path.endswith(".gz") else path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    written, identical = 0, 0
    for entry in data.manifest()["files"]:
        sources = entry.get("sources", [])
        if len(sources) != 1 or entry["path"].endswith("metadata.json"):
            continue
        target = HERE / original_path(sources[0])
        if args.only and not any(o in target.as_posix() for o in args.only):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["path"].endswith(".parquet"):
            frame = data.table(entry["path"])
            if target.suffix == ".jsonl":
                frame.to_json(target, orient="records", lines=True, force_ascii=False)
            else:
                frame.to_csv(target, index=False)
        else:
            shutil.copyfile(data.path(entry["path"]), target)
        written += 1
        expected = sources[0].get("uncompressed_sha256", sources[0]["sha256"])
        if args.check and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            identical += 1
    message = f"staged {written} files under {HERE}"
    if args.check:
        message += f"; {identical} byte-identical to the original experiment files"
    print(message)


if __name__ == "__main__":
    main()
