import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from model_artifact_promoter.manifest import (
    MANIFEST_SCHEMA_VERSION,
    TransferManifest,
    create_bundle,
    load_verified_bundle,
    verify_tree,
)


def valid_source_tree(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir(exist_ok=True)
    source_dir.joinpath("MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n",
        encoding="utf-8",
    )
    source_dir.joinpath("weights.bin").write_bytes(b"weights")
    return source_dir


def build_test_bundle(source_dir, bundle_root, source_reference, selected_metadata):
    return create_bundle(
        source_dir=source_dir,
        bundle_root=bundle_root,
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
        created_at="2026-09-15T12:00:00+00:00",
    )


@pytest.fixture
def valid_bundle(tmp_path, source_reference, selected_metadata):
    return build_test_bundle(
        valid_source_tree(tmp_path),
        tmp_path / "bundle",
        source_reference,
        selected_metadata,
    )


def test_bundle_inventory_and_checksum_verification(
    tmp_path, source_reference, selected_metadata
):
    source_dir = valid_source_tree(tmp_path)
    bundle = create_bundle(
        source_dir=source_dir,
        bundle_root=tmp_path / "bundle",
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
    )
    assert [item.relative_path for item in bundle.manifest.files] == [
        "MLmodel",
        "weights.bin",
    ]
    assert load_verified_bundle(bundle.root).manifest_sha256 == bundle.manifest_sha256


def test_corrupt_bundle_is_rejected(valid_bundle):
    (valid_bundle.model_dir / "weights.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_verified_bundle(valid_bundle.root)


@pytest.mark.parametrize("contents", [None, "", "[not-a-mapping]"])
def test_invalid_mlmodel_is_rejected(
    tmp_path, source_reference, selected_metadata, contents
):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    if contents is not None:
        (source_dir / "MLmodel").write_text(contents)
    with pytest.raises(ValueError, match="MLmodel"):
        build_test_bundle(
            source_dir, tmp_path / "bundle", source_reference, selected_metadata
        )


def test_symbolic_link_is_rejected(tmp_path, source_reference, selected_metadata):
    source_dir = valid_source_tree(tmp_path)
    (source_dir / "linked").symlink_to(source_dir / "weights.bin")
    with pytest.raises(ValueError, match="symbolic link"):
        build_test_bundle(
            source_dir, tmp_path / "bundle", source_reference, selected_metadata
        )


@pytest.mark.parametrize("mutation", ["add_file", "remove_file", "edit_manifest"])
def test_bundle_mutation_is_rejected(valid_bundle, mutation):
    if mutation == "add_file":
        (valid_bundle.model_dir / "extra.bin").write_bytes(b"extra")
    elif mutation == "remove_file":
        (valid_bundle.model_dir / "weights.bin").unlink()
    else:
        valid_bundle.root.joinpath("manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        load_verified_bundle(valid_bundle.root)


def test_untracked_bundle_root_file_is_rejected(valid_bundle):
    valid_bundle.root.joinpath("untracked.txt").write_text(
        "unexpected", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bundle root inventory"):
        load_verified_bundle(valid_bundle.root)


def test_verified_existing_bundle_is_reused(valid_bundle):
    loaded = load_verified_bundle(valid_bundle.root)
    assert loaded.root == valid_bundle.root
    assert loaded.manifest_sha256 == valid_bundle.manifest_sha256


def test_create_bundle_reuses_matching_verified_existing_bundle(
    valid_bundle, source_reference, selected_metadata
):
    reused = build_test_bundle(
        valid_bundle.model_dir,
        valid_bundle.root,
        source_reference,
        selected_metadata,
    )
    assert reused.manifest_sha256 == valid_bundle.manifest_sha256


def test_create_bundle_never_overwrites_unverified_existing_content(
    tmp_path, source_reference, selected_metadata
):
    source_dir = valid_source_tree(tmp_path)
    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    marker = bundle_root / "do-not-overwrite.txt"
    marker.write_text("preserve me", encoding="utf-8")
    with pytest.raises(ValueError):
        build_test_bundle(
            bundle_root=bundle_root,
            source_dir=source_dir,
            source_reference=source_reference,
            selected_metadata=selected_metadata,
        )
    assert marker.read_text(encoding="utf-8") == "preserve me"


def test_create_bundle_does_not_remove_concurrently_created_target(
    tmp_path, source_reference, selected_metadata, monkeypatch
):
    source_dir = valid_source_tree(tmp_path)
    bundle_root = tmp_path / "bundle"
    original_mkdir = Path.mkdir

    def racing_mkdir(path, *args, **kwargs):
        if path == bundle_root and not path.exists():
            original_mkdir(path)
            raise FileExistsError(str(path))
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)
    with pytest.raises(FileExistsError):
        build_test_bundle(
            bundle_root=bundle_root,
            source_dir=source_dir,
            source_reference=source_reference,
            selected_metadata=selected_metadata,
        )
    assert bundle_root.is_dir()


def test_existing_bundle_must_match_requested_identity(
    valid_bundle, source_reference, selected_metadata
):
    with pytest.raises(ValueError, match="destination"):
        create_bundle(
            source_dir=valid_bundle.model_dir,
            bundle_root=valid_bundle.root,
            source=source_reference,
            source_artifact_uri="dbfs:/model/artifacts",
            destination_model_name="prod.ml.other",
            destination_experiment_name="/Users/team/promotions",
            metadata=selected_metadata,
            package_version="0.1.0",
            created_at="2026-09-15T12:00:00+00:00",
        )


def test_explicit_manifest_identity_is_stable_across_rebuilds(
    tmp_path, source_reference, selected_metadata
):
    source_dir = valid_source_tree(tmp_path)
    arguments = {
        "source_dir": source_dir,
        "source": source_reference,
        "source_artifact_uri": "dbfs:/model/artifacts",
        "destination_model_name": "prod.ml.churn",
        "destination_experiment_name": "/Users/team/promotions",
        "metadata": selected_metadata,
        "package_version": "0.1.0",
        "created_at": "2026-09-15T12:00:00+00:00",
    }
    first = create_bundle(bundle_root=tmp_path / "first", **arguments)
    second = create_bundle(bundle_root=tmp_path / "second", **arguments)
    assert first.manifest_sha256 == second.manifest_sha256


def test_manifest_state_is_deeply_immutable_and_round_trips(valid_bundle):
    manifest = valid_bundle.manifest
    with pytest.raises(TypeError):
        manifest.source["model_name"] = "changed"
    with pytest.raises(TypeError):
        manifest.metadata["params"]["new"] = "value"
    with pytest.raises(FrozenInstanceError):
        manifest.created_at = "changed"
    assert TransferManifest.from_dict(manifest.to_dict()) == manifest
    assert isinstance(manifest.to_dict()["files"], list)


def test_manifest_sidecar_is_verified_before_manifest_fields(valid_bundle):
    valid_bundle.root.joinpath("manifest.json").write_text(
        json.dumps({"schema_version": 999}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="manifest checksum"):
        load_verified_bundle(valid_bundle.root)


def test_unsupported_manifest_schema_version_is_named(valid_bundle):
    manifest_path = valid_bundle.root / "manifest.json"
    contents = valid_bundle.manifest.to_dict()
    contents["schema_version"] = 999
    serialized = json.dumps(
        contents, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    manifest_path.write_bytes(serialized)
    import hashlib

    valid_bundle.root.joinpath("manifest.sha256").write_text(
        hashlib.sha256(serialized).hexdigest(), encoding="ascii"
    )
    with pytest.raises(ValueError, match="unsupported manifest schema version 999"):
        load_verified_bundle(valid_bundle.root)


def test_verify_tree_rejects_symlinks_added_to_bundle(valid_bundle):
    (valid_bundle.model_dir / "linked").symlink_to(
        valid_bundle.model_dir / "weights.bin"
    )
    with pytest.raises(ValueError, match="symbolic link"):
        verify_tree(valid_bundle.model_dir, valid_bundle.manifest.files)


def test_manifest_schema_version_is_one():
    assert MANIFEST_SCHEMA_VERSION == 1
