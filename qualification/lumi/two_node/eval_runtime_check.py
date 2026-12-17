"""Stream-check evaluator runtime/source before launch, on the allocated worker."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def verify(path, expected):
    before = stamp(path)
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        actual = digest.hexdigest()
    if actual != expected.replace("sha256:", "", 1) or stamp(path) != before:
        raise RuntimeError(f"Runtime bytes mismatch or changed while hashing: {path}")
    return {"path": str(path), "sha256": actual, "stat": before}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-pins", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    files = json.loads(args.source_pins.read_text())["files"]
    observed = {}
    for role in ("image", "overlay"):
        observed[role] = verify(Path(pins[role]["path"]), pins[role]["sha256"])
    actual_files = {str(p.relative_to(args.source)) for p in args.source.rglob("*") if p.is_file()}
    if actual_files != set(files):
        raise RuntimeError("Evaluator source file membership differs from exact Git archive")
    observed["source"] = {
        name: verify(args.source / name, expected) for name, expected in files.items()
    }
    result = {
        "status": "passed",
        "files": observed,
        "hostname": os.uname().nodename,
        "scheduler": {
            key: os.environ[key] for key in ("SLURM_JOB_ID", "SLURM_STEP_ID") if key in os.environ
        },
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(
        "Verified runtime image, overlay and",
        len(files),
        "exact evaluator source files",
        flush=True,
    )


if __name__ == "__main__":
    main()
