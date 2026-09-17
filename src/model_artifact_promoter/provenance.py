"""Deterministic promotion identities and reserved provenance tags."""

import hashlib
import importlib.metadata
import json

from model_artifact_promoter.models import SourceReference


TAG_PREFIX = "model_artifact_promoter."
TAG_PROMOTION_ID = f"{TAG_PREFIX}promotion_id"
TAG_ATTEMPT_ID = f"{TAG_PREFIX}attempt_id"
TAG_ATTEMPT_KIND = f"{TAG_PREFIX}attempt_kind"
TAG_SOURCE_WORKSPACE_ID = f"{TAG_PREFIX}source_workspace_id"
TAG_SOURCE_HOST = f"{TAG_PREFIX}source_host"
TAG_SOURCE_MODEL_NAME = f"{TAG_PREFIX}source_model_name"
TAG_SOURCE_MODEL_VERSION = f"{TAG_PREFIX}source_model_version"
TAG_SOURCE_RUN_ID = f"{TAG_PREFIX}source_run_id"
TAG_MANIFEST_SHA256 = f"{TAG_PREFIX}manifest_sha256"
TAG_MANIFEST_SCHEMA_VERSION = f"{TAG_PREFIX}manifest_schema_version"
TAG_PROMOTION_TIMESTAMP = f"{TAG_PREFIX}promotion_timestamp"
TAG_TRANSFER_STATE = f"{TAG_PREFIX}transfer_state"
TAG_REGISTRATION_CREATE_ISSUED = f"{TAG_PREFIX}registration_create_issued"
TAG_PACKAGE_VERSION = f"{TAG_PREFIX}package_version"
PARAM_REGISTRATION_CREATE_OWNER = (
    "model_artifact_promoter.registration_create_owner"
)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_promotion_id(
    source: SourceReference, destination_model_name: str
) -> str:
    """Return the stable identity of a source model promotion destination."""
    identity = {
        "destination_model_name": destination_model_name,
        "host": source.host,
        "model_name": source.model_name,
        "model_version": source.model_version,
        "run_id": source.run_id,
        "workspace_id": source.workspace_id,
    }
    return hashlib.sha256(_canonical_json(identity)).hexdigest()


def provenance_tags(
    *,
    source: SourceReference,
    promotion_id: str,
    attempt_id: str,
    manifest_sha256: str,
    manifest_schema_version: int,
    package_version: str,
    promotion_timestamp: str,
    forced: bool,
) -> dict[str, str]:
    """Build the reserved tags attached to one promotion attempt."""
    return {
        TAG_PROMOTION_ID: str(promotion_id),
        TAG_ATTEMPT_ID: str(attempt_id),
        TAG_ATTEMPT_KIND: "forced" if forced else "normal",
        TAG_SOURCE_WORKSPACE_ID: str(source.workspace_id),
        TAG_SOURCE_HOST: str(source.host),
        TAG_SOURCE_MODEL_NAME: str(source.model_name),
        TAG_SOURCE_MODEL_VERSION: str(source.model_version),
        TAG_SOURCE_RUN_ID: str(source.run_id),
        TAG_MANIFEST_SHA256: str(manifest_sha256),
        TAG_MANIFEST_SCHEMA_VERSION: str(manifest_schema_version),
        TAG_PACKAGE_VERSION: str(package_version),
        TAG_PROMOTION_TIMESTAMP: str(promotion_timestamp),
    }


def installed_package_version() -> str:
    """Return the installed promoter distribution version."""
    return importlib.metadata.version("model-artifact-promoter")
