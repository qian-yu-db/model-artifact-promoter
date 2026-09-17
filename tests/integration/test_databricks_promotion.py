import dataclasses
import hashlib
from pathlib import Path

import mlflow
from mlflow.artifacts import download_artifacts
import pytest

from model_artifact_promoter import (
    PromotionDisposition,
    PromotionError,
    PromotionErrorCode,
)
from model_artifact_promoter.provenance import (
    TAG_MANIFEST_SHA256,
    TAG_PROMOTION_ID,
    TAG_SOURCE_HOST,
    TAG_SOURCE_MODEL_NAME,
    TAG_SOURCE_MODEL_VERSION,
    TAG_SOURCE_RUN_ID,
    TAG_SOURCE_WORKSPACE_ID,
    TAG_TRANSFER_STATE,
)


def _tree_checksums(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _download_model(client, profile, model_name, model_version, target):
    target.mkdir()
    artifact_uri = client.get_model_version_download_uri(
        model_name, model_version
    )
    return Path(
        download_artifacts(
            artifact_uri=artifact_uri,
            dst_path=str(target),
            tracking_uri=f"databricks://{profile}",
        )
    )


def _assert_metadata_and_provenance(live_fixture, result):
    run = live_fixture.destination_client.get_run(result.destination.run_id)
    assert run.data.params["max_depth"] == "not-applicable"
    history = live_fixture.destination_client.get_metric_history(
        result.destination.run_id, "validation_accuracy"
    )
    assert sorted(
        (point.value, point.timestamp, point.step) for point in history
    ) == [(0.75, 1000, 0), (1.0, 2000, 1)]
    assert run.data.tags["team"] == "promotion-test"

    version = live_fixture.destination_client.get_model_version(
        result.destination.model_name,
        result.destination.model_version,
    )
    assert version.status == "READY"
    assert version.tags["change_ticket"] == "TEST-1"

    expected = {
        TAG_PROMOTION_ID: result.promotion_id,
        TAG_SOURCE_WORKSPACE_ID: str(result.source.workspace_id),
        TAG_SOURCE_HOST: result.source.host,
        TAG_SOURCE_MODEL_NAME: result.source.model_name,
        TAG_SOURCE_MODEL_VERSION: result.source.model_version,
        TAG_SOURCE_RUN_ID: result.source.run_id,
        TAG_MANIFEST_SHA256: result.manifest_sha256,
    }
    for key, value in expected.items():
        assert run.data.tags[key] == value
        assert version.tags[key] == value
    assert run.data.tags[TAG_TRANSFER_STATE] == "VERIFIED"


@pytest.mark.databricks
def test_promotes_with_exact_metadata_artifacts_and_idempotency(
    live_fixture, tmp_path
):
    created = live_fixture.promote()
    reused = live_fixture.promote()
    forced = live_fixture.promote(force_new_version=True)

    assert created.disposition is PromotionDisposition.CREATED
    assert reused.disposition is PromotionDisposition.REUSED
    assert reused.destination.model_version == created.destination.model_version
    assert forced.destination.model_version != created.destination.model_version
    _assert_metadata_and_provenance(live_fixture, created)

    source_path = _download_model(
        live_fixture.source_client,
        live_fixture.config.source_profile,
        live_fixture.request.source_model_name,
        live_fixture.request.source_model_version,
        tmp_path / "source-download",
    )
    destination_path = _download_model(
        live_fixture.destination_client,
        live_fixture.config.destination_profile,
        created.destination.model_name,
        created.destination.model_version,
        tmp_path / "destination-download",
    )
    source_checksums = _tree_checksums(source_path)
    destination_checksums = _tree_checksums(destination_path)
    assert source_checksums
    assert destination_checksums == source_checksums

    features = [[0.0], [1.0], [2.0], [3.0]]
    source_model = mlflow.pyfunc.load_model(source_path)
    destination_model = mlflow.pyfunc.load_model(destination_path)
    assert list(destination_model.predict(features)) == list(
        source_model.predict(features)
    )


@pytest.mark.databricks
def test_appends_without_overwriting_existing_model(live_fixture):
    live_fixture.destination_client.create_registered_model(
        live_fixture.destination_model_name,
        description="Destination-owned description",
    )
    live_fixture.record_destination_model()

    result = live_fixture.promote()

    assert result.destination.model_version == "1"
    registered = live_fixture.destination_client.get_registered_model(
        live_fixture.destination_model_name
    )
    assert registered.description == "Destination-owned description"


def _list_exact_experiment_runs(client, experiment_name):
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return []
    return list(client.search_runs(experiment_ids=[experiment.experiment_id]))


@pytest.mark.databricks
def test_missing_schema_fails_before_run_creation(live_fixture):
    request = dataclasses.replace(
        live_fixture.request,
        destination_model_name=(
            f"{live_fixture.destination_catalog}."
            f"absent_{live_fixture.suffix}.map_missing_{live_fixture.suffix}"
        ),
    )
    before = _list_exact_experiment_runs(
        live_fixture.destination_client,
        request.destination_experiment_name,
    )

    with pytest.raises(PromotionError) as raised:
        live_fixture.promote(request=request)

    assert raised.value.code is PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND
    assert _list_exact_experiment_runs(
        live_fixture.destination_client,
        request.destination_experiment_name,
    ) == before
