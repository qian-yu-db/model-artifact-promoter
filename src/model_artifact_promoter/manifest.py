"""Immutable, checksummed transfer bundles for model artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import yaml

from model_artifact_promoter.metadata import SelectedMetadata
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import compute_promotion_id


MANIFEST_SCHEMA_VERSION = 1
_HASH_CHUNK_SIZE = 1024 * 1024
_MANIFEST_FILENAME = "manifest.json"
_MANIFEST_DIGEST_FILENAME = "manifest.sha256"
_MODEL_DIRECTORY_NAME = "model"


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _deep_freeze(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    return value


def _deep_thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _deep_thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class FileDigest:
    relative_path: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> FileDigest:
        try:
            relative_path = value["relative_path"]
            size_bytes = value["size_bytes"]
            sha256 = value["sha256"]
        except KeyError as error:
            raise ValueError(f"manifest file entry is missing {error.args[0]!r}") from error
        if not isinstance(relative_path, str):
            raise ValueError("manifest file relative_path must be a string")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
            raise ValueError("manifest file size_bytes must be an integer")
        if not isinstance(sha256, str):
            raise ValueError("manifest file sha256 must be a string")
        return cls(relative_path, size_bytes, sha256)


@dataclass(frozen=True)
class TransferManifest:
    schema_version: int
    package_version: str
    promotion_id: str
    created_at: str
    source: Mapping[str, object]
    destination: Mapping[str, str]
    metadata: Mapping[str, object]
    files: tuple[FileDigest, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _deep_freeze(self.source))
        object.__setattr__(self, "destination", _deep_freeze(self.destination))
        object.__setattr__(self, "metadata", _deep_freeze(self.metadata))
        object.__setattr__(self, "files", tuple(self.files))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "package_version": self.package_version,
            "promotion_id": self.promotion_id,
            "created_at": self.created_at,
            "source": _deep_thaw(self.source),
            "destination": _deep_thaw(self.destination),
            "metadata": _deep_thaw(self.metadata),
            "files": [item.to_dict() for item in self.files],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TransferManifest:
        required = (
            "schema_version",
            "package_version",
            "promotion_id",
            "created_at",
            "source",
            "destination",
            "metadata",
            "files",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"manifest is missing required field {missing[0]!r}")

        schema_version = value["schema_version"]
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            raise ValueError("manifest schema_version must be an integer")
        strings = {
            key: value[key]
            for key in ("package_version", "promotion_id", "created_at")
        }
        invalid_string = next(
            (key for key, item in strings.items() if not isinstance(item, str)), None
        )
        if invalid_string is not None:
            raise ValueError(f"manifest {invalid_string} must be a string")
        for key in ("source", "destination", "metadata"):
            if not isinstance(value[key], Mapping):
                raise ValueError(f"manifest {key} must be a mapping")
        files = value["files"]
        if not isinstance(files, list):
            raise ValueError("manifest files must be a list")
        if any(not isinstance(item, Mapping) for item in files):
            raise ValueError("manifest files entries must be mappings")
        return cls(
            schema_version=schema_version,
            package_version=strings["package_version"],
            promotion_id=strings["promotion_id"],
            created_at=strings["created_at"],
            source=value["source"],
            destination=value["destination"],
            metadata=value["metadata"],
            files=tuple(FileDigest.from_dict(item) for item in files),
        )


@dataclass(frozen=True)
class TransferBundle:
    root: Path
    model_dir: Path
    manifest: TransferManifest
    manifest_sha256: str


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"manifest JSON contains non-finite number {value}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _confined_path(path: Path, root: Path) -> Path:
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"artifact path escapes root: {path}") from error
    return path


def _inventory_tree(root: Path) -> tuple[FileDigest, ...]:
    if root.is_symlink():
        raise ValueError(f"symbolic link is not allowed: {root}")
    if not root.is_dir():
        raise ValueError(f"artifact root is not a directory: {root}")
    root = root.resolve(strict=True)
    files: list[FileDigest] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        current = Path(directory)
        for name in sorted(directory_names):
            child = current / name
            if child.is_symlink():
                raise ValueError(f"symbolic link is not allowed: {child}")
            _confined_path(child, root)
            if not child.is_dir():
                raise ValueError(f"artifact path is not a regular directory: {child}")
        for name in sorted(file_names):
            child = current / name
            if child.is_symlink():
                raise ValueError(f"symbolic link is not allowed: {child}")
            _confined_path(child, root)
            if not child.is_file():
                raise ValueError(f"artifact path is not a regular file: {child}")
            relative_path = child.relative_to(root).as_posix()
            files.append(
                FileDigest(relative_path, child.stat().st_size, _sha256_file(child))
            )
    return tuple(sorted(files, key=lambda item: item.relative_path))


def _validate_mlmodel(root: Path) -> None:
    mlmodel = root / "MLmodel"
    if mlmodel.is_symlink() or not mlmodel.is_file():
        raise ValueError("model artifact must contain a root MLmodel file")
    try:
        value = yaml.safe_load(mlmodel.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"MLmodel is invalid: {error}") from error
    if not isinstance(value, Mapping) or not value:
        raise ValueError("MLmodel must be a non-empty YAML mapping")


def _validated_relative_path(relative_path: str) -> PurePosixPath:
    candidate = PurePosixPath(relative_path)
    if (
        not relative_path
        or candidate.is_absolute()
        or candidate == PurePosixPath(".")
        or ".." in candidate.parts
    ):
        raise ValueError(f"manifest file path escapes model root: {relative_path!r}")
    return candidate


def verify_tree(root: Path, expected_files: Iterable[FileDigest]) -> None:
    """Verify artifact confinement, inventory, sizes, checksums, and MLmodel."""
    expected = tuple(expected_files)
    expected_by_path: dict[str, FileDigest] = {}
    for item in expected:
        _validated_relative_path(item.relative_path)
        if item.relative_path in expected_by_path:
            raise ValueError(f"duplicate manifest file path: {item.relative_path}")
        expected_by_path[item.relative_path] = item

    actual = _inventory_tree(Path(root))
    actual_by_path = {item.relative_path: item for item in actual}
    added = sorted(actual_by_path.keys() - expected_by_path.keys())
    removed = sorted(expected_by_path.keys() - actual_by_path.keys())
    if added or removed:
        raise ValueError(
            f"model file inventory mismatch; added={added!r}, removed={removed!r}"
        )
    for relative_path, expected_item in expected_by_path.items():
        actual_item = actual_by_path[relative_path]
        if actual_item.size_bytes != expected_item.size_bytes:
            raise ValueError(f"size/checksum mismatch for model file {relative_path!r}")
        if actual_item.sha256 != expected_item.sha256:
            raise ValueError(f"checksum mismatch for model file {relative_path!r}")
    _validate_mlmodel(Path(root))


def _copy_tree(source: Path, destination: Path, files: tuple[FileDigest, ...]) -> None:
    destination.mkdir()
    source_root = source.resolve(strict=True)
    for item in files:
        relative = _validated_relative_path(item.relative_path)
        source_path = source_root.joinpath(*relative.parts)
        if source_path.is_symlink():
            raise ValueError(f"symbolic link is not allowed: {source_path}")
        _confined_path(source_path, source_root)
        if not source_path.is_file():
            raise ValueError(f"artifact path is not a regular file: {source_path}")
        destination_path = destination.joinpath(*relative.parts)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)


def _manifest_from_inputs(
    *,
    source: SourceReference,
    source_artifact_uri: str,
    destination_model_name: str,
    destination_experiment_name: str,
    metadata: SelectedMetadata,
    package_version: str,
    created_at: str,
    files: tuple[FileDigest, ...],
) -> TransferManifest:
    return TransferManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        package_version=package_version,
        promotion_id=compute_promotion_id(source, destination_model_name),
        created_at=created_at,
        source=_source_manifest_value(source, source_artifact_uri),
        destination={
            "model_name": destination_model_name,
            "experiment_name": destination_experiment_name,
        },
        metadata=metadata.to_dict(),
        files=files,
    )


def _source_manifest_value(
    source: SourceReference, source_artifact_uri: str
) -> dict[str, object]:
    return {
        "workspace_id": source.workspace_id,
        "host": source.host,
        "model_name": source.model_name,
        "model_version": source.model_version,
        "run_id": source.run_id,
        "artifact_uri": source_artifact_uri,
    }


def _assert_bundle_matches_inputs(
    bundle: TransferBundle,
    *,
    source: SourceReference,
    source_artifact_uri: str,
    destination: Mapping[str, str],
    metadata: SelectedMetadata,
    package_version: str,
    files: tuple[FileDigest, ...],
    created_at: str | None,
) -> None:
    manifest = bundle.manifest
    expected_source = _source_manifest_value(source, source_artifact_uri)
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError("existing bundle manifest schema does not match request")
    if manifest.package_version != package_version:
        raise ValueError("existing bundle package version does not match request")
    if dict(manifest.destination) != dict(destination):
        raise ValueError("existing bundle destination does not match request")
    if manifest.promotion_id != compute_promotion_id(
        source, destination["model_name"]
    ):
        raise ValueError("existing bundle promotion identity does not match request")
    if manifest.source.get("artifact_uri") != source_artifact_uri:
        raise ValueError("existing bundle source artifact URI does not match request")
    if dict(manifest.source) != expected_source:
        raise ValueError("existing bundle source identity does not match request")
    if _deep_thaw(manifest.metadata) != metadata.to_dict():
        raise ValueError("existing bundle metadata does not match request")
    if manifest.files != files:
        raise ValueError("existing bundle source artifacts do not match request")
    if created_at is not None and manifest.created_at != created_at:
        raise ValueError("existing bundle creation timestamp does not match request")


def _path_identity(path: Path) -> tuple[int, int]:
    status = path.stat(follow_symlinks=False)
    return status.st_dev, status.st_ino


def _snapshot_owned_paths(
    root: Path,
) -> tuple[tuple[Path, tuple[int, int], str | None], ...]:
    paths = tuple(root.rglob("*"))
    return tuple(
        (
            path.relative_to(root),
            _path_identity(path),
            None if path.is_dir() else _sha256_file(path),
        )
        for path in paths
    )


def _remove_owned_paths(
    root: Path,
    root_identity: tuple[int, int],
    owned_paths: tuple[tuple[Path, tuple[int, int], str | None], ...],
) -> None:
    try:
        if _path_identity(root) != root_identity:
            return
    except FileNotFoundError:
        return

    for relative_path, identity, sha256 in sorted(
        owned_paths,
        key=lambda item: len(item[0].parts),
        reverse=True,
    ):
        path = root / relative_path
        try:
            if _path_identity(path) != identity or path.is_symlink():
                continue
            if sha256 is None:
                if path.is_dir():
                    path.rmdir()
            elif path.is_file() and _sha256_file(path) == sha256:
                path.unlink()
        except (FileNotFoundError, OSError):
            continue

    try:
        if _path_identity(root) == root_identity:
            root.rmdir()
    except (FileNotFoundError, OSError):
        pass


def load_verified_bundle(bundle_root: Path) -> TransferBundle:
    """Load a bundle only after authenticating its manifest and model tree."""
    root = Path(bundle_root)
    if root.is_symlink():
        raise ValueError(f"symbolic link is not allowed: {root}")
    if not root.is_dir():
        raise ValueError(f"bundle root is not a directory: {root}")
    root = root.resolve(strict=True)
    allowed_root_entries = {
        _MANIFEST_FILENAME,
        _MANIFEST_DIGEST_FILENAME,
        _MODEL_DIRECTORY_NAME,
    }
    root_entries = tuple(root.iterdir())
    symbolic_link = next((path for path in root_entries if path.is_symlink()), None)
    if symbolic_link is not None:
        raise ValueError(f"symbolic link is not allowed: {symbolic_link}")
    actual_root_entries = {path.name for path in root_entries}
    if actual_root_entries != allowed_root_entries:
        added = sorted(actual_root_entries - allowed_root_entries)
        removed = sorted(allowed_root_entries - actual_root_entries)
        raise ValueError(
            f"bundle root inventory mismatch; added={added!r}, removed={removed!r}"
        )
    manifest_path = root / _MANIFEST_FILENAME
    digest_path = root / _MANIFEST_DIGEST_FILENAME
    model_dir = root / _MODEL_DIRECTORY_NAME
    for path in (manifest_path, digest_path):
        if path.is_symlink():
            raise ValueError(f"symbolic link is not allowed: {path}")
        if not path.is_file():
            raise ValueError(f"bundle is missing {path.name}")
        _confined_path(path, root)

    try:
        expected_digest = digest_path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"manifest checksum sidecar is invalid: {error}") from error
    if len(expected_digest) != 64 or any(
        character not in "0123456789abcdef" for character in expected_digest
    ):
        raise ValueError("manifest checksum sidecar must contain a lowercase SHA-256")
    manifest_bytes = manifest_path.read_bytes()
    actual_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_digest != expected_digest:
        raise ValueError("manifest checksum does not match manifest.sha256")

    try:
        value = json.loads(manifest_bytes, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"manifest JSON is invalid: {error}") from error
    if not isinstance(value, Mapping):
        raise ValueError("manifest must be a JSON object")
    schema_version = value.get("schema_version")
    if schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported manifest schema version {schema_version!r}")
    if _canonical_json(value) != manifest_bytes:
        raise ValueError("manifest JSON is not canonically encoded")
    manifest = TransferManifest.from_dict(value)
    verify_tree(model_dir, manifest.files)
    return TransferBundle(root, model_dir, manifest, actual_digest)


def create_bundle(
    *,
    source_dir: Path,
    bundle_root: Path,
    source: SourceReference,
    source_artifact_uri: str,
    destination_model_name: str,
    destination_experiment_name: str,
    metadata: SelectedMetadata,
    package_version: str,
    created_at: str | None = None,
) -> TransferBundle:
    """Create a verified bundle or safely reuse matching verified content."""
    root = Path(bundle_root)
    destination = {
        "model_name": destination_model_name,
        "experiment_name": destination_experiment_name,
    }
    source_path = Path(source_dir)
    files = _inventory_tree(source_path)
    _validate_mlmodel(source_path)
    if root.exists() or root.is_symlink():
        existing = load_verified_bundle(root)
        _assert_bundle_matches_inputs(
            existing,
            source=source,
            source_artifact_uri=source_artifact_uri,
            destination=destination,
            metadata=metadata,
            package_version=package_version,
            files=files,
            created_at=created_at,
        )
        return existing

    timestamp = created_at if created_at is not None else datetime.now(timezone.utc).isoformat()
    manifest = _manifest_from_inputs(
        source=source,
        source_artifact_uri=source_artifact_uri,
        destination_model_name=destination_model_name,
        destination_experiment_name=destination_experiment_name,
        metadata=metadata,
        package_version=package_version,
        created_at=timestamp,
        files=files,
    )
    manifest_bytes = _canonical_json(manifest.to_dict())
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=root.parent))
    try:
        _copy_tree(source_path, staging / _MODEL_DIRECTORY_NAME, files)
        verify_tree(staging / _MODEL_DIRECTORY_NAME, files)
        staging.joinpath(_MANIFEST_FILENAME).write_bytes(manifest_bytes)
        staging.joinpath(_MANIFEST_DIGEST_FILENAME).write_text(
            manifest_sha256, encoding="ascii"
        )
        load_verified_bundle(staging)
        owned_paths = _snapshot_owned_paths(staging)
        try:
            root.mkdir()
        except FileExistsError:
            winner = load_verified_bundle(root)
            _assert_bundle_matches_inputs(
                winner,
                source=source,
                source_artifact_uri=source_artifact_uri,
                destination=destination,
                metadata=metadata,
                package_version=package_version,
                files=files,
                created_at=created_at,
            )
            return winner
        owned_root_identity = _path_identity(root)
        try:
            for child in staging.iterdir():
                child.rename(root / child.name)
            return load_verified_bundle(root)
        except Exception:
            if root.exists() or root.is_symlink():
                if _path_identity(root) != owned_root_identity:
                    winner = load_verified_bundle(root)
                    _assert_bundle_matches_inputs(
                        winner,
                        source=source,
                        source_artifact_uri=source_artifact_uri,
                        destination=destination,
                        metadata=metadata,
                        package_version=package_version,
                        files=files,
                        created_at=created_at,
                    )
                    return winner
                _remove_owned_paths(root, owned_root_identity, owned_paths)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
