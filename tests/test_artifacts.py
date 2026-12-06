from hashlib import sha256
from pathlib import Path
import zipfile

import pytest

from reproduce.download import extract_verified


def spec_and_volume(tmp_path, filename, content, manifest_hash=None):
    manifest_content = (
        "path,bytes,sha256\n"
        f"{filename},{len(content)},{manifest_hash or sha256(content).hexdigest()}\n"
    ).encode()
    zip_path = tmp_path / "volume.zip"
    with zipfile.ZipFile(zip_path, "w") as volume:
        volume.writestr(filename, content)
        volume.writestr("MANIFEST.csv", manifest_content)
    return zip_path, {"bytes": zip_path.stat().st_size, "sha256": sha256(zip_path.read_bytes()).hexdigest(),
                      "manifest_sha256": sha256(manifest_content).hexdigest(), "files": 1}


def test_validated_volume_is_repeatable(tmp_path: Path):
    volume, spec = spec_and_volume(tmp_path, "records/example.json", b"{}")
    target = tmp_path / "output"
    assert extract_verified(volume, target, spec) == 1
    assert extract_verified(volume, target, spec) == 1
    assert (target / "records/example.json").read_bytes() == b"{}"


def test_invalid_member_checksum_leaves_output_unpublished(tmp_path):
    volume, spec = spec_and_volume(tmp_path, "example.json", b"{}", manifest_hash="0" * 64)
    target = tmp_path / "output"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        extract_verified(volume, target, spec)
    assert not (target / "example.json").exists()


def test_zip_path_is_confined(tmp_path):
    volume, spec = spec_and_volume(tmp_path, "../outside", b"x")
    with pytest.raises(ValueError, match="Invalid archive member path"):
        extract_verified(volume, tmp_path / "output", spec)
    assert not (tmp_path / "outside").exists()
