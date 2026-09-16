from importlib.metadata import version

from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_MANIFEST_SCHEMA_VERSION,
    TAG_MANIFEST_SHA256,
    TAG_PACKAGE_VERSION,
    TAG_PROMOTION_ID,
    TAG_PROMOTION_TIMESTAMP,
    TAG_SOURCE_HOST,
    TAG_SOURCE_MODEL_NAME,
    TAG_SOURCE_MODEL_VERSION,
    TAG_SOURCE_RUN_ID,
    TAG_SOURCE_WORKSPACE_ID,
    compute_promotion_id,
    installed_package_version,
    provenance_tags,
)


def test_promotion_id_is_stable_and_destination_specific(source_reference):
    first = compute_promotion_id(source_reference, "prod.ml.churn")
    second = compute_promotion_id(source_reference, "prod.ml.churn")
    changed = compute_promotion_id(source_reference, "prod.ml.churn_v2")
    assert first == second
    assert first != changed
    assert len(first) == 64


def test_provenance_tags_include_exact_string_values(source_reference):
    tags = provenance_tags(
        source=source_reference,
        promotion_id="promotion-1",
        attempt_id="attempt-1",
        manifest_sha256="a" * 64,
        manifest_schema_version=1,
        package_version="0.1.0",
        promotion_timestamp="2026-09-15T12:00:00+00:00",
        forced=False,
    )

    assert tags == {
        TAG_PROMOTION_ID: "promotion-1",
        TAG_ATTEMPT_ID: "attempt-1",
        TAG_ATTEMPT_KIND: "normal",
        TAG_SOURCE_WORKSPACE_ID: "11",
        TAG_SOURCE_HOST: "https://source.example",
        TAG_SOURCE_MODEL_NAME: "dev.ml.churn",
        TAG_SOURCE_MODEL_VERSION: "5",
        TAG_SOURCE_RUN_ID: "run-5",
        TAG_MANIFEST_SHA256: "a" * 64,
        TAG_MANIFEST_SCHEMA_VERSION: "1",
        TAG_PACKAGE_VERSION: "0.1.0",
        TAG_PROMOTION_TIMESTAMP: "2026-09-15T12:00:00+00:00",
    }
    assert all(isinstance(value, str) for value in tags.values())


def test_forced_provenance_tag_marks_attempt_kind(source_reference):
    tags = provenance_tags(
        source=source_reference,
        promotion_id="promotion-1",
        attempt_id="attempt-1",
        manifest_sha256="a" * 64,
        manifest_schema_version=1,
        package_version="0.1.0",
        promotion_timestamp="2026-09-15T12:00:00+00:00",
        forced=True,
    )
    assert tags[TAG_ATTEMPT_KIND] == "forced"


def test_installed_package_version_uses_distribution_metadata():
    assert installed_package_version() == version("model-artifact-promoter")
