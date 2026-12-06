"""Verify release volumes and unpack their individually pinned members."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs/artifacts/manifest.json"
MANIFEST_NAME = "MANIFEST.csv"
GROUPS = ("records", "models", "inputs", "full")
CHUNK = 1 << 20


def digest(stream):
    result = hashlib.sha256()
    while chunk := stream.read(CHUNK):
        result.update(chunk)
    return result.hexdigest()


def clean_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or not path.parts or any(
        part in ("..", ".") or "\\" in part or ":" in part for part in path.parts
    ):
        raise ValueError(f"Invalid archive member path: {name}")
    return path


def checked_file(path, size, sha):
    if path.stat().st_size != size:
        raise ValueError(f"File length mismatch: {path.name}")
    with path.open("rb") as stream:
        if digest(stream) != sha:
            raise ValueError(f"Checksum mismatch: {path.name}")


def load_entries(archive):
    files = archive.infolist()
    names = [entry.filename for entry in files]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate ZIP members")
    for entry in files:
        clean_relative(entry.filename)
        mode = entry.external_attr >> 16
        if entry.is_dir() or stat.S_ISLNK(mode):
            raise ValueError(f"Expected a regular file: {entry.filename}")
    with archive.open(MANIFEST_NAME) as raw:
        rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")))
    manifest_names = [row["path"] for row in rows]
    if len(manifest_names) != len(set(manifest_names)) or set(names) != {
        *manifest_names, MANIFEST_NAME
    }:
        raise ValueError("Archive members differ from its manifest")
    return rows


def existing_or_new(root, relative):
    path = root
    for part in clean_relative(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlink in destination path: {relative}")
    return path


def extract_verified(volume_path, output, spec):
    checked_file(volume_path, spec["bytes"], spec["sha256"])
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("Output root may not be a symlink")
    with zipfile.ZipFile(volume_path) as archive:
        with archive.open(MANIFEST_NAME) as stream:
            if digest(stream) != spec["manifest_sha256"]:
                raise ValueError("Member manifest checksum differs from the release index")
        entries = load_entries(archive)
        if len(entries) != spec["files"]:
            raise ValueError("Volume file count differs from the release index")
        with tempfile.TemporaryDirectory(prefix=".extract-", dir=output) as scratch:
            staging = Path(scratch)
            targets = []
            for row in entries:
                name = row["path"]
                size = int(row["bytes"])
                sha = row["sha256"]
                if archive.getinfo(name).file_size != size:
                    raise ValueError(f"ZIP reports a wrong size: {name}")
                target = existing_or_new(output, name)
                if target.exists():
                    checked_file(target, size, sha)
                    continue
                source = staging / name
                source.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as raw, source.open("xb") as saved:
                    shutil.copyfileobj(raw, saved, CHUNK)
                checked_file(source, size, sha)
                targets.append((source, target))
            for source, target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.hardlink_to(source)
                except FileExistsError:
                    if not target.is_file() or target.is_symlink():
                        raise
                    with source.open("rb") as stream:
                        checked_file(target, source.stat().st_size, digest(stream))
    return len(entries)


def get_volume(entry, local, cache, base_url):
    name = entry["filename"]
    if clean_relative(name).name != name:
        raise ValueError("Volume name must be a basename")
    if local is not None:
        return local / name
    if "RECORD_ID" in base_url:
        raise ValueError("The Zenodo record is not assigned. Pass --from-directory for local volumes.")
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Expected a public HTTPS artifact repository")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if path.exists():
        return path
    url = base_url.rstrip("/") + "/" + urllib.parse.quote(name)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as stream:
                shutil.copyfileobj(stream, temporary, CHUNK)
            temporary.close()
            checked_file(pending, entry["bytes"], entry["sha256"])
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--from-directory", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "release_data/volumes")
    parser.add_argument("--output", type=Path, default=ROOT / "release_data")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    if manifest["schema"] != "closed-loop-surrogates-artifacts-v1":
        raise ValueError("Unsupported artifact index")
    for group in dict.fromkeys(args.groups):
        entries = manifest["groups"].get(group)
        if not entries:
            raise ValueError(f"No verified volumes indexed for {group}")
        for entry in entries:
            volume = get_volume(entry, args.from_directory, args.cache, manifest["base_url"])
            count = extract_verified(volume, args.output, entry)
            print(f"{volume.name}: verified {count} files")


if __name__ == "__main__":
    main()
