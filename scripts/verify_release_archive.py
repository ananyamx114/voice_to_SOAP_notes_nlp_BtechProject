"""Verify the complete inventory of a downloaded final model archive; never unpickle it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha256(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def verify(archive: Path, inventory: Path) -> dict:
    manifest = json.loads(inventory.read_text(encoding="utf-8"))
    with archive.open("rb") as stream:
        actual = sha256(stream)
    if actual != manifest["sha256"]:
        raise ValueError("Archive SHA256 mismatch")
    expected = {row["path"]: row for row in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise ValueError("Duplicate inventory path")
    with tarfile.open(archive, "r:*") as source:
        members = source.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError("Archive membership differs from inventory")
        for member in members:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe archive member")
            if member.size != expected[member.name]["bytes"]:
                raise ValueError("Member size mismatch")
            with source.extractfile(member) as stream:
                digest = sha256(stream)
            if digest != expected[member.name]["sha256"]:
                raise ValueError("Member SHA256 mismatch: " + member.name)
    return {"status": "verified", "files": len(expected), "sha256": actual}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.inventory), indent=2))


if __name__ == "__main__":
    main()
