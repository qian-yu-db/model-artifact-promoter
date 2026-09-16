import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import provenance_tags
from model_artifact_promoter.registration import (
    register_and_verify,
    resume_and_verify,
    verify_existing_ready_version,
)


def version(number, status, tags, description="Candidate"):
    return SimpleNamespace(
        version=number,
        status=status,
        tags=tags,
        run_id="dst-run",
        description=description,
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


def expected_version_tags(bundle):
    return provenance_tags(
        source=source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id="attempt-1",
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=False,
    )


def fake_destination_run():
    return DestinationRun(
        experiment_id="dst-exp",
        run_id="dst-run",
        attempt_id="attempt-1",
    )


def configure_ready_version(client, bundle, version_number):
    client.get_model_version.return_value = version(
        version_number,
        "READY",
        expected_version_tags(bundle),
    )
    client.get_model_version_download_uri.return_value = (
        f"dbfs:/registered/{version_number}"
    )


def corrupt_copy(bundle):
    copied = bundle.root.parent / "corrupt-registered-model"
    shutil.copytree(bundle.model_dir, copied)
    copied.joinpath("weights.bin").write_bytes(b"corrupt")
    return copied


def test_registration_polls_to_ready_and_verifies_artifact(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version(
        "7", "PENDING_REGISTRATION", {}
    )
    client.get_model_version.side_effect = [
        version("7", "PENDING_REGISTRATION", {}),
        version("7", "READY", expected_version_tags(bundle)),
    ]
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    downloader = MagicMock(return_value=str(bundle.model_dir))
    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=promotion_request,
        connection=destination_connection,
        downloader=downloader,
        sleep=lambda delay: None,
    )
    assert result.model_version == "7"
    assert client.create_model_version.call_args.kwargs["source"] == (
        "runs:/dst-run/model"
    )
    assert client.create_model_version.call_args.kwargs["await_creation_for"] == 0
    downloader.assert_called_once_with(
        artifact_uri="dbfs:/registered/7",
        tracking_uri=client.tracking_uri,
    )


def test_timeout_contains_pending_identifiers(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version(
        "7", "PENDING_REGISTRATION", {}
    )
    client.get_model_version.return_value = version(
        "7", "PENDING_REGISTRATION", {}
    )
    clock = iter([0, promotion_request.registration_timeout_seconds + 1])
    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
            monotonic=lambda: next(clock),
            sleep=lambda delay: None,
        )
    assert raised.value.code is PromotionErrorCode.REGISTRATION_TIMEOUT
    assert raised.value.retryable is True
    assert raised.value.resources.destination_model_version == "7"


def test_terminal_registration_failure_is_not_deleted(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version(
        "7", "FAILED_REGISTRATION", {}
    )
    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )
    assert raised.value.code is PromotionErrorCode.REGISTRATION_FAILED
    client.delete_model_version.assert_not_called()


def test_ready_version_repairs_mutable_metadata(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.get_model_version.side_effect = [
        version("7", "READY", {}, description=None),
        version("7", "READY", expected_version_tags(bundle)),
    ]
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
    )
    assert client.set_model_version_tag.call_count == len(
        expected_version_tags(bundle)
    )
    client.update_model_version.assert_called_once()


def test_conflicting_ready_run_is_rejected(
    bundle, promotion_request, destination_connection
):
    conflicting = version("7", "READY", expected_version_tags(bundle))
    conflicting.run_id = "another-run"
    destination_connection.mlflow_client.get_model_version.return_value = conflicting
    with pytest.raises(PromotionError) as raised:
        verify_existing_ready_version(
            bundle=bundle,
            model_version="7",
            expected_run_id="expected-run",
            request=promotion_request,
            connection=destination_connection,
        )
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_registered_artifact_corruption_is_rejected(
    bundle, promotion_request, destination_connection
):
    configure_ready_version(
        destination_connection.mlflow_client, bundle, version_number="7"
    )
    with pytest.raises(PromotionError) as raised:
        resume_and_verify(
            bundle=bundle,
            model_version="7",
            expected_run_id="dst-run",
            request=promotion_request,
            connection=destination_connection,
            downloader=MagicMock(return_value=str(corrupt_copy(bundle))),
        )
    assert raised.value.code is PromotionErrorCode.CHECKSUM_MISMATCH


def test_resume_never_creates_another_version(
    bundle, promotion_request, destination_connection
):
    configure_ready_version(
        destination_connection.mlflow_client, bundle, version_number="7"
    )
    resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
    )
    destination_connection.mlflow_client.create_model_version.assert_not_called()


def test_ambiguous_create_reconciles_without_second_version(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_model_version.side_effect = requests.ConnectionError("response lost")
    client.search_model_versions.side_effect = [
        [],
        [version("7", "PENDING_REGISTRATION", expected_version_tags(bundle))],
    ]
    client.get_model_version.return_value = version(
        "7", "READY", expected_version_tags(bundle)
    )
    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
        sleep=lambda delay: None,
    )
    assert result.model_version == "7"
    client.create_model_version.assert_called_once()


def test_later_invocation_reconciles_exact_version_before_create(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.search_model_versions.return_value = [
        version("7", "PENDING_REGISTRATION", expected_version_tags(bundle))
    ]
    client.get_model_version.return_value = version(
        "7", "READY", expected_version_tags(bundle)
    )
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"

    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
        sleep=lambda delay: None,
    )

    assert result.model_version == "7"
    client.create_model_version.assert_not_called()


def test_multiple_exact_reconciliation_matches_are_a_conflict(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    client.search_model_versions.return_value = [
        version("7", "PENDING_REGISTRATION", expected_version_tags(bundle)),
        version("8", "READY", expected_version_tags(bundle)),
    ]

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    client.create_model_version.assert_not_called()


def test_ambiguous_create_without_visible_match_is_retryable(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    create_error = requests.ConnectionError("response lost")
    client.create_model_version.side_effect = create_error
    client.search_model_versions.side_effect = [[], []]

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is PromotionErrorCode.REGISTRATION_FAILED
    assert raised.value.retryable is True
    assert raised.value.resources.destination_run_id == "dst-run"
    assert raised.value.cause is create_error
    client.create_model_version.assert_called_once()
