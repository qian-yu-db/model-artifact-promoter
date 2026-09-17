from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.retry import RetryPolicy
from model_artifact_promoter.source import (
    ResolvedSource,
    download_source_artifact,
    resolve_source,
)
from tests.unit.fakes import (
    mlflow_http_error,
    mlflow_not_found_error,
    raise_or_return,
)


def fake_run(run_id):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id),
        data=SimpleNamespace(params={}, metrics={}, tags={}),
    )


@pytest.fixture
def resolved_source(source_reference, selected_metadata):
    return ResolvedSource(
        reference=source_reference,
        artifact_uri="dbfs:/logged/model",
        metadata=selected_metadata,
    )


def test_resolve_uses_exact_version_and_run(
    promotion_request, source_connection, source_identity
):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id="run-5", description="Candidate", tags={}
    )
    source_connection.mlflow_client.get_registered_model.return_value = SimpleNamespace(
        description="Churn"
    )
    source_connection.mlflow_client.get_run.return_value = fake_run("run-5")
    source_connection.mlflow_client.get_model_version_download_uri.return_value = (
        "dbfs:/logged/model"
    )

    resolved = resolve_source(
        promotion_request,
        source_connection,
        source_identity,
        sleep=lambda delay: None,
    )

    assert resolved.reference.run_id == "run-5"
    assert resolved.artifact_uri == "dbfs:/logged/model"
    source_connection.mlflow_client.get_model_version.assert_called_once_with(
        promotion_request.source_model_name, "5"
    )


def test_expected_run_mismatch_fails_before_download(
    promotion_request, source_connection, source_identity
):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id="actual-run", description=None, tags={}
    )
    guarded = replace(promotion_request, expected_source_run_id="expected-run")

    with pytest.raises(PromotionError) as raised:
        resolve_source(guarded, source_connection, source_identity)

    assert raised.value.code is PromotionErrorCode.SOURCE_RUN_MISMATCH


def test_download_uses_public_helper_and_explicit_tracking_uri(
    tmp_path, resolved_source, source_connection
):
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    downloader = MagicMock(return_value=str(downloaded))

    path = download_source_artifact(
        resolved_source,
        source_connection,
        tmp_path,
        downloader=downloader,
    )

    downloader.assert_called_once_with(
        artifact_uri=resolved_source.artifact_uri,
        dst_path=str(tmp_path),
        tracking_uri=source_connection.mlflow_client.tracking_uri,
    )
    assert path == downloaded


def test_source_without_run_id_is_rejected(
    promotion_request, source_connection, source_identity
):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id=None, description=None, tags={}
    )

    with pytest.raises(PromotionError) as raised:
        resolve_source(promotion_request, source_connection, source_identity)

    assert raised.value.code is PromotionErrorCode.SOURCE_NOT_FOUND


@pytest.mark.parametrize(
    ("remote_error", "expected_code"),
    [
        (mlflow_not_found_error(), PromotionErrorCode.SOURCE_NOT_FOUND),
        (mlflow_http_error(401), PromotionErrorCode.AUTHENTICATION_FAILED),
        (mlflow_http_error(403), PromotionErrorCode.PERMISSION_DENIED),
    ],
)
def test_source_remote_errors_are_classified(
    promotion_request, source_connection, source_identity, remote_error, expected_code
):
    source_connection.mlflow_client.get_model_version.side_effect = remote_error

    with pytest.raises(PromotionError) as raised:
        resolve_source(promotion_request, source_connection, source_identity)

    assert raised.value.code is expected_code


def test_download_requires_existing_directory(tmp_path, resolved_source, source_connection):
    with pytest.raises(PromotionError) as raised:
        download_source_artifact(
            resolved_source,
            source_connection,
            tmp_path,
            downloader=lambda **kwargs: str(tmp_path / "missing"),
        )

    assert raised.value.code is PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED


def test_transient_download_is_retried(tmp_path, resolved_source, source_connection):
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    outcomes = [requests.ConnectionError("retry"), str(downloaded)]

    result = download_source_artifact(
        resolved_source,
        source_connection,
        tmp_path,
        downloader=lambda **kwargs: raise_or_return(outcomes.pop(0)),
        retry_policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )

    assert result == downloaded


def test_transient_source_read_is_retried(
    promotion_request, source_connection, source_identity
):
    client = source_connection.mlflow_client
    client.get_model_version.side_effect = [
        requests.ConnectionError("temporary model-version read failure"),
        SimpleNamespace(run_id="run-5", description="Candidate", tags={}),
    ]
    client.get_registered_model.return_value = SimpleNamespace(description="Churn")
    client.get_run.return_value = fake_run("run-5")
    client.get_model_version_download_uri.return_value = "dbfs:/logged/model"

    resolved = resolve_source(
        promotion_request,
        source_connection,
        source_identity,
        sleep=lambda delay: None,
    )

    assert resolved.reference.run_id == "run-5"
    assert client.get_model_version.call_count == 2
