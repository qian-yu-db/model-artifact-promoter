import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest
import requests
from mlflow.entities import Metric, Param, RunTag

from model_artifact_promoter.destination import (
    ensure_registered_model,
    verify_destination_run,
    write_destination_run,
)
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.manifest import create_bundle
from model_artifact_promoter.metadata import MetricRecord, SelectedMetadata
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import TAG_ATTEMPT_ID, TAG_TRANSFER_STATE, provenance_tags
from model_artifact_promoter.retry import RetryPolicy
from tests.unit.fakes import (
    mlflow_http_error,
    mlflow_not_found_error,
    resource_already_exists_error,
)


def source_from_bundle(bundle):
    value = bundle.manifest.source
    return SourceReference(
        workspace_id=int(value["workspace_id"]),
        host=str(value["host"]),
        model_name=str(value["model_name"]),
        model_version=str(value["model_version"]),
        run_id=str(value["run_id"]),
    )


def expected_run_tags(bundle, transfer_state="VERIFIED"):
    tags = provenance_tags(
        source=source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id="attempt-1",
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=False,
    )
    tags.update(bundle.manifest.metadata["run_tags"])
    tags[TAG_TRANSFER_STATE] = transfer_state
    return tags


def destination_run_with_selected_metadata(run_id, bundle, transfer_state="VERIFIED"):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, experiment_id="dst-exp", status="FINISHED"),
        data=SimpleNamespace(
            params=dict(bundle.manifest.metadata["params"]),
            metrics={},
            tags=expected_run_tags(bundle, transfer_state),
        ),
    )


def configure_created_run(connection, run_id):
    connection.mlflow_client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, experiment_id="dst-exp")
    )


def configure_successful_transfer(connection, bundle):
    configure_created_run(connection, "dst-run")
    connection.mlflow_client.download_artifacts.return_value = str(bundle.model_dir)
    connection.mlflow_client.get_run.return_value = (
        destination_run_with_selected_metadata("dst-run", bundle)
    )
    histories = bundle.manifest.metadata["metrics"]
    connection.mlflow_client.get_metric_history.side_effect = lambda run_id, key: [
        Metric(**point) for point in histories[key]
    ]


def existing_model(description):
    return SimpleNamespace(name="prod.ml.churn", description=description, tags={})


def corrupt_copy(bundle):
    copied = bundle.root.parent / "corrupt-model"
    shutil.copytree(bundle.model_dir, copied)
    copied.joinpath("weights.bin").write_bytes(b"corrupt")
    return copied


def bundle_with_metric_points(bundle, count):
    points = tuple(
        MetricRecord("accuracy", float(index), 1000 + index, index)
        for index in range(count)
    )
    metadata = SelectedMetadata(
        params={"max_depth": "4"},
        metrics={"accuracy": points},
        run_tags={"team": "risk"},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Candidate",
    )
    return create_bundle(
        source_dir=bundle.model_dir,
        bundle_root=bundle.root.parent / "populated-bundle",
        source=source_from_bundle(bundle),
        source_artifact_uri=str(bundle.manifest.source["artifact_uri"]),
        destination_model_name=str(bundle.manifest.destination["model_name"]),
        destination_experiment_name=str(bundle.manifest.destination["experiment_name"]),
        metadata=metadata,
        package_version=bundle.manifest.package_version,
        created_at=bundle.manifest.created_at,
    )


def test_complete_transfer_finishes_destination_run(bundle, destination_connection):
    configure_successful_transfer(destination_connection, bundle)

    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )

    assert result.run_id == "dst-run"
    assert result.experiment_id == "dst-exp"
    destination_connection.mlflow_client.log_artifacts.assert_called_once_with(
        "dst-run", str(bundle.model_dir), artifact_path="model"
    )
    destination_connection.mlflow_client.set_terminated.assert_called_once_with(
        "dst-run", status="FINISHED"
    )
    assert all(
        call.kwargs["synchronous"] is True
        for call in destination_connection.mlflow_client.log_batch.call_args_list
    )
    destination_connection.mlflow_client.set_tag.assert_called_once_with(
        "dst-run", TAG_TRANSFER_STATE, "VERIFIED", synchronous=True
    )
    destination_connection.mlflow_client.download_artifacts.assert_called_once_with(
        "dst-run", "model", dst_path=ANY
    )


def test_partial_upload_marks_run_failed_and_preserves_cause(
    bundle, destination_connection
):
    configure_created_run(destination_connection, "dst-run")
    upload_error = OSError("upload stopped")
    destination_connection.mlflow_client.log_artifacts.side_effect = upload_error

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.ARTIFACT_UPLOAD_FAILED
    assert raised.value.cause is upload_error
    destination_connection.mlflow_client.set_terminated.assert_called_once_with(
        "dst-run", status="FAILED"
    )


def test_metadata_batches_never_exceed_one_hundred(bundle, destination_connection):
    populated = bundle_with_metric_points(bundle, count=205)
    configure_successful_transfer(destination_connection, populated)

    write_destination_run(
        bundle=populated,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )

    metric_batches = [
        call.kwargs["metrics"]
        for call in destination_connection.mlflow_client.log_batch.call_args_list
        if call.kwargs.get("metrics")
    ]
    assert [len(batch) for batch in metric_batches] == [100, 100, 5]
    first = metric_batches[0][0]
    assert isinstance(first, Metric)
    assert (first.timestamp, first.step) == (1000, 0)
    entities = [
        entity
        for call in destination_connection.mlflow_client.log_batch.call_args_list
        for key in ("params", "metrics", "tags")
        for entity in call.kwargs[key]
    ]
    assert any(isinstance(entity, Param) for entity in entities)
    assert any(isinstance(entity, RunTag) for entity in entities)


def test_post_upload_checksum_mismatch_marks_failed(bundle, destination_connection):
    configure_created_run(destination_connection, "dst-run")
    destination_connection.mlflow_client.download_artifacts.return_value = str(
        corrupt_copy(bundle)
    )

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.CHECKSUM_MISMATCH
    destination_connection.mlflow_client.set_terminated.assert_called_with(
        "dst-run", status="FAILED"
    )


def test_checksum_failure_is_marked_failed_even_if_stale_run_read_looks_finished(
    bundle, destination_connection
):
    configure_created_run(destination_connection, "dst-run")
    destination_connection.mlflow_client.get_run.return_value = (
        destination_run_with_selected_metadata("dst-run", bundle)
    )
    destination_connection.mlflow_client.download_artifacts.return_value = str(
        corrupt_copy(bundle)
    )

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.CHECKSUM_MISMATCH
    destination_connection.mlflow_client.set_terminated.assert_called_with(
        "dst-run", status="FAILED"
    )


def test_transient_upload_is_retried(bundle, destination_connection):
    configure_successful_transfer(destination_connection, bundle)
    destination_connection.mlflow_client.log_artifacts.side_effect = [
        requests.ConnectionError("retry"),
        None,
    ]

    write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
        retry_policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )

    assert destination_connection.mlflow_client.log_artifacts.call_count == 2


def test_transient_verification_download_is_retried(
    bundle, destination_connection
):
    configure_successful_transfer(destination_connection, bundle)
    destination_connection.mlflow_client.download_artifacts.side_effect = [
        requests.ConnectionError("temporary verification download failure"),
        str(bundle.model_dir),
    ]

    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
        retry_policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )

    assert result.run_id == "dst-run"
    assert destination_connection.mlflow_client.download_artifacts.call_count == 2


def test_exhausted_transient_verification_download_remains_retryable(
    bundle, destination_connection
):
    configure_created_run(destination_connection, "dst-run")
    destination_connection.mlflow_client.get_run.return_value = (
        destination_run_with_selected_metadata("dst-run", bundle)
    )
    error = requests.ConnectionError("verification download unavailable")
    destination_connection.mlflow_client.download_artifacts.side_effect = error

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
            retry_policy=RetryPolicy(max_attempts=1, max_elapsed_seconds=10),
            sleep=lambda delay: None,
        )

    assert raised.value.code is PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED
    assert raised.value.retryable is True
    assert raised.value.cause is error


def test_verification_download_uses_and_removes_an_owned_directory(
    bundle, destination_connection
):
    configure_successful_transfer(destination_connection, bundle)
    observed = {}

    def download_artifacts(run_id, artifact_path, *, dst_path):
        observed["root"] = Path(dst_path)
        copied = Path(dst_path) / "model"
        shutil.copytree(bundle.model_dir, copied)
        return str(copied)

    destination_connection.mlflow_client.download_artifacts.side_effect = (
        download_artifacts
    )

    write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )

    assert not observed["root"].exists()


def test_ambiguous_finish_response_is_reconciled_before_failing_run(
    bundle, destination_connection
):
    configure_successful_transfer(destination_connection, bundle)
    destination_connection.mlflow_client.set_terminated.side_effect = (
        requests.ConnectionError("finish response lost")
    )

    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
        retry_policy=RetryPolicy(max_attempts=1, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )

    assert result.run_id == "dst-run"
    assert all(
        call.kwargs.get("status") != "FAILED"
        for call in destination_connection.mlflow_client.set_terminated.call_args_list
    )


def test_ambiguous_run_create_reconciles_without_second_create(
    bundle, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_run.side_effect = requests.ConnectionError("response lost")
    client.search_runs.return_value = [
        destination_run_with_selected_metadata("dst-run", bundle)
    ]
    client.get_run.return_value = client.search_runs.return_value[0]
    client.download_artifacts.return_value = str(bundle.model_dir)

    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )

    assert result.run_id == "dst-run"
    client.create_run.assert_called_once()
    assert client.search_runs.call_args.kwargs["filter_string"] == (
        f"tags.`{TAG_ATTEMPT_ID}` = 'attempt-1'"
    )


def test_unsafe_attempt_id_is_rejected_before_run_creation(
    bundle, destination_connection
):
    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt'1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.INVALID_INPUT
    assert raised.value.retryable is False
    destination_connection.mlflow_client.create_run.assert_not_called()
    destination_connection.mlflow_client.search_runs.assert_not_called()


def test_ambiguous_run_create_with_multiple_matches_is_a_conflict(
    bundle, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_run.side_effect = requests.ConnectionError("response lost")
    client.search_runs.return_value = [
        destination_run_with_selected_metadata("dst-1", bundle),
        destination_run_with_selected_metadata("dst-2", bundle),
    ]

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    client.create_run.assert_called_once()
    client.set_terminated.assert_not_called()


def test_ambiguous_run_create_without_match_is_retryable(bundle, destination_connection):
    client = destination_connection.mlflow_client
    create_error = requests.ConnectionError("response lost")
    client.create_run.side_effect = create_error
    client.search_runs.return_value = []

    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_WRITE_FAILED
    assert raised.value.retryable is True
    assert raised.value.cause is create_error
    client.create_run.assert_called_once()


def test_verify_destination_run_rechecks_metadata_provenance_and_artifacts(
    bundle, destination_connection
):
    configure_successful_transfer(destination_connection, bundle)

    result = verify_destination_run(
        bundle=bundle,
        connection=destination_connection,
        run_id="dst-run",
    )

    assert result.run_id == "dst-run"
    assert result.attempt_id == "attempt-1"
    destination_connection.mlflow_client.download_artifacts.assert_called_once_with(
        "dst-run", "model", dst_path=ANY
    )


def test_verify_destination_run_retries_transient_safe_reads(
    bundle, destination_connection
):
    configure_successful_transfer(destination_connection, bundle)
    run = destination_run_with_selected_metadata("dst-run", bundle)
    destination_connection.mlflow_client.get_run.side_effect = [
        requests.ConnectionError("temporary run read failure"),
        run,
    ]

    result = verify_destination_run(
        bundle=bundle,
        connection=destination_connection,
        run_id="dst-run",
        sleep=lambda delay: None,
    )

    assert result.run_id == "dst-run"
    assert destination_connection.mlflow_client.get_run.call_count == 2


def test_missing_model_is_created_with_source_description(bundle, destination_connection):
    destination_connection.mlflow_client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        existing_model("Source description"),
    ]

    ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )

    destination_connection.mlflow_client.create_registered_model.assert_called_once_with(
        "prod.ml.churn", description="Churn model"
    )


def test_existing_model_is_not_updated(bundle, destination_connection):
    destination_connection.mlflow_client.get_registered_model.return_value = existing_model(
        "Destination-owned"
    )

    result = ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )

    assert result.description == "Destination-owned"
    destination_connection.mlflow_client.create_registered_model.assert_not_called()
    destination_connection.mlflow_client.update_registered_model.assert_not_called()


def test_registered_model_lookup_retries_transient_read(
    bundle, destination_connection
):
    client = destination_connection.mlflow_client
    client.get_registered_model.side_effect = [
        requests.ConnectionError("temporary registered-model read failure"),
        existing_model("Destination-owned"),
    ]

    result = ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
        sleep=lambda delay: None,
    )

    assert result.description == "Destination-owned"
    assert client.get_registered_model.call_count == 2


def test_model_create_race_rereads_winner(bundle, destination_connection):
    client = destination_connection.mlflow_client
    client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        existing_model("winner"),
    ]
    client.create_registered_model.side_effect = resource_already_exists_error()

    result = ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )

    assert result.description == "winner"
    assert client.get_registered_model.call_count == 2


def test_transient_model_reread_after_successful_create_is_retryable(
    bundle, destination_connection
):
    client = destination_connection.mlflow_client
    reread_error = requests.ConnectionError("reread interrupted")
    client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        reread_error,
    ]

    with pytest.raises(PromotionError) as raised:
        ensure_registered_model(
            bundle=bundle,
            connection=destination_connection,
            model_name="prod.ml.churn",
            retry_policy=RetryPolicy(max_attempts=1, max_elapsed_seconds=10),
            sleep=lambda delay: None,
        )

    assert raised.value.retryable is True
    assert raised.value.cause is reread_error


def test_permanent_model_reread_after_ambiguous_create_is_not_retryable(
    bundle, destination_connection
):
    client = destination_connection.mlflow_client
    create_error = requests.ConnectionError("create response lost")
    reread_error = mlflow_http_error(403)
    client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        reread_error,
    ]
    client.create_registered_model.side_effect = create_error

    with pytest.raises(PromotionError) as raised:
        ensure_registered_model(
            bundle=bundle,
            connection=destination_connection,
            model_name="prod.ml.churn",
        )

    assert raised.value.retryable is False
    assert raised.value.cause is reread_error
