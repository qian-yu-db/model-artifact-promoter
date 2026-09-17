import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest
import requests

from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.manifest import create_bundle
from model_artifact_promoter.metadata import SelectedMetadata
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_REGISTRATION_CREATE_ISSUED,
    provenance_tags,
)
from model_artifact_promoter.registration import (
    register_and_verify,
    resume_and_verify,
    verify_existing_ready_version,
)
from tests.unit.fakes import mlflow_http_error


class Page(list):
    def __init__(self, values, token=None):
        super().__init__(values)
        self.token = token


CREATE_OWNER_PARAM = "model_artifact_promoter.registration_create_owner"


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


def expected_provenance_tags(bundle, *, forced=False):
    return provenance_tags(
        source=source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id="attempt-1",
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=forced,
    )


def expected_version_tags(bundle, *, forced=False):
    tags = dict(bundle.manifest.metadata["model_version_tags"])
    tags.update(expected_provenance_tags(bundle, forced=forced))
    return tags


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
    configure_run_identity(client, bundle)


def configure_run_identity(client, bundle, *, attempt_id="attempt-1", forced=False):
    tags = expected_provenance_tags(bundle, forced=forced)
    tags[TAG_ATTEMPT_ID] = attempt_id
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="dst-run", status="FINISHED"),
        data=SimpleNamespace(tags=tags),
    )


def configure_owner_claim(client, bundle):
    state = {
        "params": {},
        "tags": expected_version_tags(bundle),
    }

    def get_run(run_id):
        return SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, status="FINISHED"),
            data=SimpleNamespace(
                params=dict(state["params"]),
                tags=dict(state["tags"]),
            ),
        )

    def log_param(run_id, key, value, *, synchronous=None):
        state["params"].setdefault(key, value)

    def set_tag(run_id, key, value, *, synchronous=None):
        state["tags"][key] = value

    client.get_run.side_effect = get_run
    client.log_param.side_effect = log_param
    client.set_tag.side_effect = set_tag
    return state


def corrupt_copy(bundle):
    copied = bundle.root.parent / "corrupt-registered-model"
    shutil.copytree(bundle.model_dir, copied)
    copied.joinpath("weights.bin").write_bytes(b"corrupt")
    return copied


def test_registration_polls_to_ready_and_verifies_artifact(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    configure_owner_claim(client, bundle)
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
        dst_path=ANY,
        tracking_uri=client.tracking_uri,
    )
    client.log_param.assert_called_once_with(
        "dst-run", CREATE_OWNER_PARAM, ANY, synchronous=True
    )
    client.set_tag.assert_called_once_with(
        "dst-run",
        TAG_REGISTRATION_CREATE_ISSUED,
        "attempt-1",
        synchronous=True,
    )


def test_timeout_contains_pending_identifiers(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    configure_owner_claim(client, bundle)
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
    configure_owner_claim(client, bundle)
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
    configure_run_identity(client, bundle)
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


def test_ready_version_repairs_and_rereads_caller_selected_model_version_tag(
    bundle, promotion_request, destination_connection
):
    metadata = SelectedMetadata(
        params={},
        metrics={},
        run_tags={},
        model_version_tags={"change_ticket": "CHG-7"},
        registered_model_description="Churn model",
        model_version_description="Candidate",
    )
    tagged_bundle = create_bundle(
        source_dir=bundle.model_dir,
        bundle_root=bundle.root.parent / "tagged-bundle",
        source=source_from_bundle(bundle),
        source_artifact_uri=str(bundle.manifest.source["artifact_uri"]),
        destination_model_name=str(bundle.manifest.destination["model_name"]),
        destination_experiment_name=str(
            bundle.manifest.destination["experiment_name"]
        ),
        metadata=metadata,
        package_version=bundle.manifest.package_version,
        created_at=bundle.manifest.created_at,
    )
    client = destination_connection.mlflow_client
    missing_user_tag = expected_provenance_tags(tagged_bundle)
    client.get_model_version.side_effect = [
        version("7", "READY", missing_user_tag),
        version("7", "READY", expected_version_tags(tagged_bundle)),
    ]
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    configure_run_identity(client, tagged_bundle)

    resume_and_verify(
        bundle=tagged_bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(tagged_bundle.model_dir)),
    )

    client.set_model_version_tag.assert_any_call(
        name="prod.ml.churn",
        version="7",
        key="change_ticket",
        value="CHG-7",
    )
    assert client.get_model_version.call_count == 2


def test_resume_uses_stored_forced_attempt_kind_not_current_request_flag(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    forced_tags = expected_version_tags(bundle, forced=True)
    client.get_model_version.return_value = version("7", "READY", forced_tags)
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    configure_run_identity(client, bundle, forced=True)

    result = resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
    )

    assert result.model_version == "7"


def test_conflicting_ready_run_is_rejected(
    bundle, promotion_request, destination_connection
):
    conflicting = version("7", "READY", expected_version_tags(bundle))
    conflicting.run_id = "another-run"
    destination_connection.mlflow_client.get_model_version.return_value = conflicting
    configure_run_identity(destination_connection.mlflow_client, bundle)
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


def test_registered_artifact_download_uses_and_removes_owned_directory(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    configure_ready_version(client, bundle, version_number="7")
    observed = {}

    def downloader(*, artifact_uri, dst_path, tracking_uri):
        observed["root"] = Path(dst_path)
        copied = Path(dst_path) / "model"
        shutil.copytree(bundle.model_dir, copied)
        return str(copied)

    resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=promotion_request,
        connection=destination_connection,
        downloader=downloader,
    )

    assert not observed["root"].exists()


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
    configure_owner_claim(client, bundle)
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
    configure_owner_claim(client, bundle)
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


def test_reconciliation_reads_every_model_version_page_before_create(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    match = version("107", "READY", expected_version_tags(bundle))
    client.search_model_versions.side_effect = [
        Page([version(str(index), "READY", {}) for index in range(100)], "next"),
        Page([match]),
    ]
    client.create_model_version.side_effect = AssertionError(
        "create must not run before every reconciliation page is inspected"
    )
    client.get_model_version_download_uri.return_value = "dbfs:/registered/107"
    configure_run_identity(client, bundle)

    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=promotion_request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
        sleep=lambda delay: None,
    )

    assert result.model_version == "107"
    assert client.search_model_versions.call_args_list[1].kwargs["page_token"] == "next"
    client.create_model_version.assert_not_called()


def test_same_attempt_never_creates_again_after_ambiguous_no_match(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    state = configure_owner_claim(client, bundle)
    client.search_model_versions.side_effect = [Page([]), Page([]), Page([])]
    client.create_model_version.side_effect = requests.ConnectionError("response lost")

    with pytest.raises(PromotionError):
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert state["params"][CREATE_OWNER_PARAM]
    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.retryable is True
    client.create_model_version.assert_called_once()


def test_resume_rejects_model_version_attempt_conflicting_with_run(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    conflicting_tags = expected_version_tags(bundle)
    conflicting_tags[TAG_ATTEMPT_ID] = "other-attempt"
    client.get_model_version.return_value = version("7", "READY", conflicting_tags)
    configure_run_identity(client, bundle)

    with pytest.raises(PromotionError) as raised:
        resume_and_verify(
            bundle=bundle,
            model_version="7",
            expected_run_id="dst-run",
            request=promotion_request,
            connection=destination_connection,
            downloader=MagicMock(return_value=str(bundle.model_dir)),
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    client.set_model_version_tag.assert_not_called()


def test_ready_observed_after_registration_deadline_is_rejected(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    configure_owner_claim(client, bundle)
    request = replace(promotion_request, registration_timeout_seconds=1)
    client.create_model_version.return_value = version(
        "7", "PENDING_REGISTRATION", {}
    )
    client.get_model_version.return_value = version(
        "7", "READY", expected_version_tags(bundle)
    )
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    clock = iter([0.0, 0.0, 0.0, 0.5, 0.5, 1.1])

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=request,
            connection=destination_connection,
            downloader=MagicMock(return_value=str(bundle.model_dir)),
            monotonic=lambda: next(clock),
            sleep=lambda delay: None,
        )

    assert raised.value.code is PromotionErrorCode.REGISTRATION_TIMEOUT


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (401, PromotionErrorCode.AUTHENTICATION_FAILED),
        (403, PromotionErrorCode.PERMISSION_DENIED),
        (404, PromotionErrorCode.REGISTRATION_FAILED),
        (400, PromotionErrorCode.REGISTRATION_FAILED),
    ],
)
def test_definite_create_failure_is_not_treated_as_ambiguous(
    bundle, promotion_request, destination_connection, status, expected_code
):
    client = destination_connection.mlflow_client
    configure_owner_claim(client, bundle)
    error = mlflow_http_error(status)
    client.search_model_versions.return_value = Page([])
    client.create_model_version.side_effect = error

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is expected_code
    assert raised.value.retryable is False
    assert raised.value.cause is error
    assert client.search_model_versions.call_count == 1


def test_transient_poll_read_never_sleeps_past_registration_deadline(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    request = replace(promotion_request, registration_timeout_seconds=1.2)
    configure_owner_claim(client, bundle)
    client.search_model_versions.return_value = Page([])
    client.create_model_version.return_value = version(
        "7", "PENDING_REGISTRATION", {}
    )
    client.get_model_version.side_effect = [
        requests.ConnectionError("retry read"),
        version("7", "READY", expected_version_tags(bundle)),
    ]
    now = 0.0
    sleeps = []

    def monotonic():
        return now

    def sleep(delay):
        nonlocal now
        sleeps.append(delay)
        now += delay

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=request,
            connection=destination_connection,
            monotonic=monotonic,
            sleep=sleep,
        )

    assert raised.value.code is PromotionErrorCode.REGISTRATION_TIMEOUT
    assert sleeps == [1.0, pytest.approx(0.2)]
    assert client.get_model_version.call_count == 1


def test_only_stored_create_owner_may_create_version(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    state = configure_owner_claim(client, bundle)
    client.search_model_versions.return_value = Page([])

    def competing_log_param(run_id, key, value, *, synchronous=None):
        state["params"][key] = "competing-owner"

    client.log_param.side_effect = competing_log_param
    client.create_model_version.side_effect = AssertionError(
        "a losing owner must never create a model version"
    )

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is PromotionErrorCode.REGISTRATION_FAILED
    assert raised.value.retryable is True
    assert state["params"][CREATE_OWNER_PARAM] == "competing-owner"
    client.log_param.assert_called_once()
    client.create_model_version.assert_not_called()


def test_definite_create_failure_retains_owner_and_observability_marker(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    state = configure_owner_claim(client, bundle)
    client.search_model_versions.return_value = Page([])
    create_error = mlflow_http_error(403)
    client.create_model_version.side_effect = create_error

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is PromotionErrorCode.PERMISSION_DENIED
    assert raised.value.retryable is False
    assert state["params"][CREATE_OWNER_PARAM]
    assert state["tags"][TAG_REGISTRATION_CREATE_ISSUED] == "attempt-1"
    client.delete_tag.assert_not_called()


def test_ambiguous_owner_write_proceeds_only_when_reread_confirms_token(
    bundle, promotion_request, destination_connection
):
    client = destination_connection.mlflow_client
    state = configure_owner_claim(client, bundle)
    client.search_model_versions.return_value = Page([])

    def ambiguous_log_param(run_id, key, value, *, synchronous=None):
        state["params"][key] = value
        raise requests.ConnectionError("owner response lost")

    client.log_param.side_effect = ambiguous_log_param
    client.create_model_version.return_value = version(
        "7", "FAILED_REGISTRATION", expected_version_tags(bundle)
    )

    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=promotion_request,
            connection=destination_connection,
        )

    assert raised.value.code is PromotionErrorCode.REGISTRATION_FAILED
    assert raised.value.retryable is False
    assert state["params"][CREATE_OWNER_PARAM]
    client.log_param.assert_called_once()
    client.create_model_version.assert_called_once()


@pytest.mark.parametrize("status", ["PENDING_REGISTRATION", "FAILED_REGISTRATION"])
def test_resume_rejects_wrong_run_before_non_ready_status_handling(
    bundle, promotion_request, destination_connection, status
):
    client = destination_connection.mlflow_client
    conflicting = version("7", status, expected_version_tags(bundle))
    conflicting.run_id = "another-run"
    client.get_model_version.return_value = conflicting
    configure_run_identity(client, bundle)
    sleep = MagicMock(
        side_effect=AssertionError("wrong-run version must fail without polling")
    )

    with pytest.raises(PromotionError) as raised:
        resume_and_verify(
            bundle=bundle,
            model_version="7",
            expected_run_id="dst-run",
            request=promotion_request,
            connection=destination_connection,
            sleep=sleep,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    sleep.assert_not_called()
