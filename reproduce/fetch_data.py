import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

DEFAULT = "https://masterthesis.sagnikdas.com/data/"
HEADERS = {"User-Agent": "ThesisReproduction/1.0"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request) as response, partial.open("wb") as stream:
        while block := response.read(1 << 20):
            stream.write(block)
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    base = args.url.rstrip("/") + "/"
    args.out.mkdir(parents=True, exist_ok=True)
    download(base + "manifest.json", args.out / "manifest.json")
    manifest = json.loads((args.out / "manifest.json").read_text(encoding="utf-8"))
    for i, entry in enumerate(manifest["files"], 1):
        target = args.out / entry["path"]
        if target.is_file() and sha256(target) == entry["sha256"]:
            continue
        print(f"[{i}/{len(manifest['files'])}] {entry['path']} ({entry['bytes'] / 2**20:.1f} MiB)")
        download(base + entry["path"], target)
        if sha256(target) != entry["sha256"]:
            raise RuntimeError(f"checksum mismatch: {entry['path']}")
    print(f"{len(manifest['files'])} files ready in {args.out}")


if __name__ == "__main__":
    main()
