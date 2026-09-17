from types import SimpleNamespace

import pytest

import model_artifact_promoter.reconcile as reconcile_module
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_MANIFEST_SCHEMA_VERSION,
    TAG_MANIFEST_SHA256,
    TAG_PACKAGE_VERSION,
    TAG_PROMOTION_ID,
    TAG_PROMOTION_TIMESTAMP,
    TAG_REGISTRATION_CREATE_ISSUED,
    TAG_TRANSFER_STATE,
)
from model_artifact_promoter.reconcile import ReconciliationAction, decide_reconciliation
from model_artifact_promoter.registration import REGISTRATION_CREATE_OWNER_PARAM
from tests.unit.fakes import mlflow_not_found_error


class Page(list):
    def __init__(self, values, token=None):
        super().__init__(values)
        self.token = token


def identity_tags(
    *,
    attempt_kind="normal",
    manifest_sha256="a" * 64,
    manifest_schema_version="1",
    package_version="0.1.0",
    promotion_timestamp="2026-09-15T12:00:00+00:00",
):
    return {
        TAG_PROMOTION_ID: "promotion-1",
        TAG_ATTEMPT_ID: "attempt-1",
        TAG_ATTEMPT_KIND: attempt_kind,
        TAG_MANIFEST_SHA256: manifest_sha256,
        TAG_MANIFEST_SCHEMA_VERSION: manifest_schema_version,
        TAG_PACKAGE_VERSION: package_version,
        TAG_PROMOTION_TIMESTAMP: promotion_timestamp,
    }


def matching_version(number, status, run_id, **identity):
    return SimpleNamespace(
        version=number,
        status=status,
        run_id=run_id,
        tags=identity_tags(**identity),
    )


def verified_run(run_id, *, attempt_kind="normal"):
    tags = identity_tags(attempt_kind=attempt_kind)
    tags[TAG_TRANSFER_STATE] = "VERIFIED"
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FINISHED"),
        data=SimpleNamespace(tags=tags, params={}),
    )


def failed_run(run_id):
    tags = identity_tags()
    tags[TAG_TRANSFER_STATE] = "FAILED"
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FAILED"),
        data=SimpleNamespace(tags=tags, params={}),
    )


def incomplete_run(run_id, *, status="RUNNING", transfer_state="UPLOADING"):
    tags = identity_tags()
    tags[TAG_TRANSFER_STATE] = transfer_state
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status=status),
        data=SimpleNamespace(tags=tags, params={}),
    )


def decide(destination_connection, *, force_new_version=False):
    return decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=force_new_version,
    )


@pytest.mark.parametrize(
    ("status", "action"),
    [
        ("READY", ReconciliationAction.REUSE_READY),
        ("PENDING_REGISTRATION", ReconciliationAction.RESUME_PENDING),
        ("FAILED_REGISTRATION", ReconciliationAction.START_NEW),
    ],
)
def test_version_status_selects_action(destination_connection, status, action):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("7", status, run_id="run-7")
    ]
    destination_connection.mlflow_client.search_runs.return_value = []
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is action


def test_verified_run_without_version_resumes(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [verified_run("run-9")]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is ReconciliationAction.RESUME_RUN
    assert decision.run_id == "run-9"


def test_highest_ready_version_is_selected(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("2", "READY", "run-2"),
        matching_version("7", "READY", "run-7"),
    ]
    decision = decide(destination_connection)
    assert decision.model_version == "7"


def test_normal_reuse_ignores_a_newer_forced_ready_version(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("2", "READY", "normal-run", attempt_kind="normal"),
        matching_version("7", "READY", "forced-run", attempt_kind="forced"),
    ]

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.REUSE_READY
    assert decision.model_version == "2"
    assert decision.run_id == "normal-run"
    assert decision.attempt_kind == "normal"


def test_forced_verified_run_without_version_is_resumed_with_stored_kind(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [
        verified_run("forced-run", attempt_kind="forced")
    ]

    decision = decide(destination_connection, force_new_version=True)

    assert decision.action is ReconciliationAction.RESUME_RUN
    assert decision.run_id == "forced-run"
    assert decision.attempt_kind == "forced"


def test_multiple_pending_versions_are_a_conflict(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "PENDING_REGISTRATION", "run-6"),
        matching_version("7", "PENDING_REGISTRATION", "run-7"),
    ]
    with pytest.raises(PromotionError) as raised:
        decide(destination_connection)
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_failed_objects_are_reported_before_new_attempt(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("4", "FAILED_REGISTRATION", "run-4")
    ]
    destination_connection.mlflow_client.search_runs.return_value = [failed_run("run-4")]
    decision = decide(destination_connection)
    assert decision.action is ReconciliationAction.START_NEW
    assert decision.prior_attempts[0].status == "FAILED_REGISTRATION"


def test_missing_destination_model_starts_new(destination_connection):
    destination_connection.mlflow_client.search_model_versions.side_effect = (
        mlflow_not_found_error()
    )
    decision = decide(destination_connection)
    assert decision.action is ReconciliationAction.START_NEW


def test_force_new_does_not_reuse_ready(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("7", "READY", "run-7")
    ]
    decision = decide(destination_connection, force_new_version=True)
    assert decision.action is ReconciliationAction.START_NEW


def test_force_new_starts_new_with_multiple_pending_versions(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "PENDING_REGISTRATION", "run-6"),
        matching_version("7", "PENDING_REGISTRATION", "run-7"),
    ]

    decision = decide(destination_connection, force_new_version=True)

    assert decision.action is ReconciliationAction.START_NEW


def test_force_new_preserves_prior_manifest_identity(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version(
            "7",
            "READY",
            "run-7",
            manifest_sha256="a" * 64,
            manifest_schema_version="1",
            package_version="0.1.0",
            promotion_timestamp="2026-09-15T12:00:00+00:00",
        )
    ]
    decision = decide(destination_connection, force_new_version=True)
    assert decision.action is ReconciliationAction.START_NEW
    assert decision.manifest_sha256 == "a" * 64
    assert decision.manifest_created_at == "2026-09-15T12:00:00+00:00"


def test_conflicting_manifest_identities_are_rejected(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "FAILED_REGISTRATION", "run-6", manifest_sha256="a" * 64),
        matching_version("7", "FAILED_REGISTRATION", "run-7", manifest_sha256="b" * 64),
    ]
    with pytest.raises(PromotionError) as raised:
        decide(destination_connection)
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_version_search_reads_all_pages_and_uses_exact_promotion_id(
    destination_connection,
):
    foreign = matching_version("99", "READY", "foreign-run")
    foreign.tags[TAG_PROMOTION_ID] = "promotion-10"
    wanted = matching_version("7", "READY", "run-7")
    pages = {None: Page([foreign], "next"), "next": Page([wanted])}
    destination_connection.mlflow_client.search_model_versions.side_effect = (
        lambda **kwargs: pages[kwargs["page_token"]]
    )

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.REUSE_READY
    assert decision.model_version == "7"
    assert destination_connection.mlflow_client.search_model_versions.call_count == 2
    first = destination_connection.mlflow_client.search_model_versions.call_args_list[0]
    assert first.kwargs["filter_string"] == "name = 'prod.ml.churn'"


@pytest.mark.parametrize(
    ("model_name", "expected_filter"),
    [
        ("prod.ml.customer's_churn", 'name = "prod.ml.customer\'s_churn"'),
        (r"prod.ml.customer\churn", r"name = 'prod.ml.customer\churn'"),
    ],
)
def test_version_search_uses_a_grammar_safe_model_name_literal(
    destination_connection, model_name, expected_filter
):
    decide_reconciliation(
        connection=destination_connection,
        destination_model_name=model_name,
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )

    call = destination_connection.mlflow_client.search_model_versions.call_args
    assert call.kwargs["filter_string"] == expected_filter


def test_run_search_reads_all_pages_and_ignores_foreign_promotions(
    destination_connection,
):
    foreign = verified_run("foreign-run")
    foreign.data.tags[TAG_PROMOTION_ID] = "promotion-10"
    wanted = verified_run("run-9")
    pages = {None: Page([foreign], "next"), "next": Page([wanted])}
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.side_effect = (
        lambda **kwargs: pages[kwargs["page_token"]]
    )

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.RESUME_RUN
    assert decision.run_id == "run-9"
    assert destination_connection.mlflow_client.search_runs.call_count == 2
    first = destination_connection.mlflow_client.search_runs.call_args_list[0]
    assert first.kwargs["experiment_ids"] == ["exp-1"]
    assert first.kwargs["filter_string"] == (
        "tags.`model_artifact_promoter.promotion_id` = 'promotion-1'"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (TAG_MANIFEST_SHA256, None),
        (TAG_MANIFEST_SHA256, "not-a-sha256"),
        (TAG_MANIFEST_SCHEMA_VERSION, "zero"),
        (TAG_PACKAGE_VERSION, ""),
        (TAG_PROMOTION_TIMESTAMP, "yesterday"),
        (TAG_ATTEMPT_ID, ""),
    ],
)
def test_incomplete_or_invalid_identity_is_a_conflict(
    destination_connection, field, value
):
    version = matching_version("7", "READY", "run-7")
    if value is None:
        version.tags.pop(field)
    else:
        version.tags[field] = value
    destination_connection.mlflow_client.search_model_versions.return_value = [version]

    with pytest.raises(PromotionError) as raised:
        decide(destination_connection)

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_reconciliation_discovery_reports_running_attempt_without_mutation(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [
        incomplete_run("run-3")
    ]

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.START_NEW
    assert decision.prior_attempts[0].run_id == "run-3"
    assert decision.prior_attempts[0].status == "UPLOADING"
    assert decision.stale_run_ids == ("run-3",)
    destination_connection.mlflow_client.set_terminated.assert_not_called()


def test_stale_run_finalization_failure_does_not_hide_prior_attempt(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [
        incomplete_run("run-3")
    ]
    destination_connection.mlflow_client.set_terminated.side_effect = RuntimeError(
        "cannot update"
    )

    decision = decide(destination_connection)
    reconcile_module.finalize_stale_running_runs(
        destination_connection, decision.stale_run_ids
    )

    assert decision.action is ReconciliationAction.START_NEW
    assert decision.prior_attempts[0].run_id == "run-3"


def test_stale_running_run_for_failed_version_is_best_effort_finalized(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("4", "FAILED_REGISTRATION", "run-4")
    ]
    destination_connection.mlflow_client.search_runs.return_value = [
        incomplete_run("run-4")
    ]

    decision = decide(destination_connection)
    reconcile_module.finalize_stale_running_runs(
        destination_connection, decision.stale_run_ids
    )

    assert decision.action is ReconciliationAction.START_NEW
    assert len(decision.prior_attempts) == 1
    destination_connection.mlflow_client.set_terminated.assert_called_once_with(
        "run-4", status="FAILED"
    )


@pytest.mark.parametrize("owner_state", ["owner", "create-issued"])
def test_verified_run_with_registration_owner_state_still_resumes(
    destination_connection, owner_state
):
    run = verified_run("run-9")
    if owner_state == "owner":
        run.data.params[REGISTRATION_CREATE_OWNER_PARAM] = "owner-token"
    else:
        run.data.tags[TAG_REGISTRATION_CREATE_ISSUED] = "attempt-1"
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [run]

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.RESUME_RUN
    assert decision.run_id == "run-9"
    destination_connection.mlflow_client.set_terminated.assert_not_called()


def test_force_new_still_rejects_conflicting_manifest_identity(
    destination_connection,
):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "READY", "run-6", manifest_sha256="a" * 64),
        matching_version("7", "READY", "run-7", manifest_sha256="b" * 64),
    ]

    with pytest.raises(PromotionError) as raised:
        decide(destination_connection, force_new_version=True)

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_no_remote_attempt_has_no_manifest_identity(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = []

    decision = decide(destination_connection)

    assert decision.action is ReconciliationAction.START_NEW
    assert decision.manifest_sha256 is None
    assert decision.manifest_schema_version is None
    assert decision.manifest_package_version is None
    assert decision.manifest_created_at is None
