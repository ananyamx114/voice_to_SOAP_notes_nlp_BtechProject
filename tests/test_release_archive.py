import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "release_archive_verifier",
    Path(__file__).resolve().parents[1] / "scripts/verify_release_archive.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ReleaseArchiveTests(unittest.TestCase):
    def fixture(self, folder, name="adapter/config.json"):
        archive = folder / "asset.tar.gz"
        content = b'{"rank":16}\n'
        with tarfile.open(archive, "w:gz") as target:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            target.addfile(member, io.BytesIO(content))
        manifest = {
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "files": [{"path": name, "bytes": len(content),
                       "sha256": hashlib.sha256(content).hexdigest()}],
        }
        inventory = folder / "inventory.json"
        inventory.write_text(json.dumps(manifest))
        return archive, inventory, manifest

    def test_valid_archive_verified_without_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive, inventory, _ = self.fixture(folder)
            self.assertEqual(MODULE.verify(archive, inventory)["files"], 1)
            self.assertFalse((folder / "adapter").exists())

    def test_changed_member_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, inventory, manifest = self.fixture(Path(directory))
            manifest["files"][0]["sha256"] = "0" * 64
            inventory.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Member SHA256"):
                MODULE.verify(archive, inventory)

    def test_extra_inventory_entry_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, inventory, manifest = self.fixture(Path(directory))
            manifest["files"].append({"path": "missing", "bytes": 0, "sha256": "0" * 64})
            inventory.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "membership"):
                MODULE.verify(archive, inventory)

    def test_parent_traversal_rejected_even_with_valid_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, inventory, _ = self.fixture(Path(directory), "../outside")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                MODULE.verify(archive, inventory)
