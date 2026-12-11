"""Stage one workload from an unpacked observability merge fixture archive."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("workload")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--scenario", default="as_is")
    args = parser.parse_args()
    workloads = json.loads((args.fixture / "fixtures.json").read_text())["workloads"]
    (workload,) = [
        item for item in workloads
        if (item["name"], item["scenario"]) == (args.workload, args.scenario)
    ]
    if args.destination.exists():
        parser.error("destination already exists")
    with tempfile.TemporaryDirectory(dir=args.destination.parent) as tmp:
        index = Path(tmp) / "index"
        index.mkdir()
        for name, digest in workload["files"].items():
            if name != Path(name).name or name.startswith(".") or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("invalid fixture entry")
            blob = args.fixture / "blobs" / digest
            with blob.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"checksum mismatch for {name}")
            os.link(blob, index / name)
        (index / "meta.json").write_text(json.dumps(workload["index_meta"]))
        index.rename(args.destination)


if __name__ == "__main__":
    main()
