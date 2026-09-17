"""Discover prior promotion attempts and choose a safe next action."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import re
from typing import Any

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.models import PriorAttempt
from model_artifact_promoter.filters import mlflow_filter_literal
from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_MANIFEST_SCHEMA_VERSION,
    TAG_MANIFEST_SHA256,
    TAG_PACKAGE_VERSION,
    TAG_PROMOTION_ID,
    TAG_PROMOTION_TIMESTAMP,
    TAG_TRANSFER_STATE,
)
from model_artifact_promoter.retry import call_with_retry, is_transient_exception


_PAGE_SIZE = 100
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class ReconciliationAction(str, Enum):
    START_NEW = "START_NEW"
    REUSE_READY = "REUSE_READY"
    RESUME_PENDING = "RESUME_PENDING"
    RESUME_RUN = "RESUME_RUN"


@dataclass(frozen=True)
class ReconciliationDecision:
    action: ReconciliationAction
    run_id: str | None = None
    model_version: str | None = None
    attempt_id: str | None = None
    attempt_kind: str | None = None
    manifest_sha256: str | None = None
    manifest_schema_version: int | None = None
    manifest_package_version: str | None = None
    manifest_created_at: str | None = None
    prior_attempts: tuple[PriorAttempt, ...] = ()
    stale_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ManifestIdentity:
    sha256: str
    schema_version: int
    package_version: str
    created_at: str


@dataclass(frozen=True)
class _RemoteObject:
    value: Any
    tags: Mapping[str, str]
    attempt_id: str
    attempt_kind: str
    identity: _ManifestIdentity


def _status_code(error: Exception) -> int | None:
    getter = getattr(error, "get_http_status_code", None)
    if callable(getter):
        value = getter()
        if isinstance(value, int):
            return value
    value = getattr(error, "status_code", None)
    if isinstance(value, int):
        return value
    value = getattr(getattr(error, "response", None), "status_code", None)
    return value if isinstance(value, int) else None


def _is_not_found(error: Exception) -> bool:
    return _status_code(error) == 404 or getattr(error, "error_code", None) == (
        "RESOURCE_DOES_NOT_EXIST"
    )


def _promotion_error(
    *,
    code: PromotionErrorCode,
    message: str,
    destination_model_name: str,
    destination_experiment_id: str,
    retryable: bool = False,
    run_id: str | None = None,
    model_version: str | None = None,
    cause: Exception | None = None,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=PromotionPhase.DESTINATION_WRITE,
        message=message,
        retryable=retryable,
        resources=PartialResources(
            destination_experiment_id=destination_experiment_id,
            destination_run_id=run_id,
            destination_model_name=destination_model_name,
            destination_model_version=model_version,
        ),
        cause=cause,
    )


def _read_error(
    error: Exception,
    *,
    message: str,
    destination_model_name: str,
    destination_experiment_id: str,
) -> PromotionError:
    status = _status_code(error)
    code = (
        PromotionErrorCode.AUTHENTICATION_FAILED
        if status == 401
        else PromotionErrorCode.PERMISSION_DENIED
        if status == 403
        else PromotionErrorCode.DESTINATION_WRITE_FAILED
    )
    return _promotion_error(
        code=code,
        message=message,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
        retryable=is_transient_exception(error),
        cause=error,
    )


def _search_versions(
    *,
    connection: WorkspaceConnection,
    destination_model_name: str,
    destination_experiment_id: str,
) -> list[Any]:
    versions: list[Any] = []
    page_token: str | None = None
    try:
        while True:
            page = call_with_retry(
                lambda page_token=page_token: connection.mlflow_client.search_model_versions(
                    filter_string=(
                        f"name = {mlflow_filter_literal(destination_model_name)}"
                    ),
                    max_results=_PAGE_SIZE,
                    page_token=page_token,
                )
            )
            versions.extend(page)
            token = getattr(page, "token", None)
            page_token = token if isinstance(token, str) and token else None
            if page_token is None:
                return versions
    except Exception as error:
        if _is_not_found(error):
            return []
        raise _read_error(
            error,
            message="destination model versions could not be searched",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
        ) from error


def _search_runs(
    *,
    connection: WorkspaceConnection,
    destination_model_name: str,
    destination_experiment_id: str,
    promotion_id: str,
) -> list[Any]:
    runs: list[Any] = []
    page_token: str | None = None
    try:
        while True:
            page = call_with_retry(
                lambda page_token=page_token: connection.mlflow_client.search_runs(
                    experiment_ids=[destination_experiment_id],
                    filter_string=(
                        f"tags.`{TAG_PROMOTION_ID}` = "
                        f"{mlflow_filter_literal(promotion_id)}"
                    ),
                    max_results=_PAGE_SIZE,
                    page_token=page_token,
                )
            )
            runs.extend(page)
            token = getattr(page, "token", None)
            page_token = token if isinstance(token, str) and token else None
            if page_token is None:
                return runs
    except Exception as error:
        raise _read_error(
            error,
            message="destination promotion runs could not be searched",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
        ) from error


def _tags(value: Any, *, is_run: bool) -> Mapping[str, str] | None:
    tags = (
        getattr(getattr(value, "data", None), "tags", None)
        if is_run
        else getattr(value, "tags", None)
    )
    return tags if isinstance(tags, Mapping) else None


def _parse_identity(
    tags: Mapping[str, str],
    *,
    destination_model_name: str,
    destination_experiment_id: str,
    run_id: str | None,
    model_version: str | None,
) -> tuple[str, str, _ManifestIdentity]:
    attempt_id = tags.get(TAG_ATTEMPT_ID)
    attempt_kind = tags.get(TAG_ATTEMPT_KIND)
    sha256 = tags.get(TAG_MANIFEST_SHA256)
    schema_text = tags.get(TAG_MANIFEST_SCHEMA_VERSION)
    package_version = tags.get(TAG_PACKAGE_VERSION)
    created_at = tags.get(TAG_PROMOTION_TIMESTAMP)

    valid_timestamp = False
    if isinstance(created_at, str) and created_at:
        try:
            timestamp = datetime.fromisoformat(created_at)
            valid_timestamp = (
                timestamp.tzinfo is not None and timestamp.utcoffset() is not None
            )
        except ValueError:
            pass
    valid_schema = (
        isinstance(schema_text, str)
        and schema_text.isdigit()
        and schema_text == str(int(schema_text))
        and int(schema_text) > 0
    )
    if not (
        isinstance(attempt_id, str)
        and bool(attempt_id)
        and attempt_kind in {"normal", "forced"}
        and isinstance(sha256, str)
        and _SHA256.fullmatch(sha256) is not None
        and valid_schema
        and isinstance(package_version, str)
        and bool(package_version)
        and valid_timestamp
    ):
        raise _promotion_error(
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination promotion has incomplete or invalid identity tags",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
            run_id=run_id,
            model_version=model_version,
        )
    return attempt_id, str(attempt_kind), _ManifestIdentity(
        sha256=sha256,
        schema_version=int(schema_text),
        package_version=package_version,
        created_at=created_at,
    )


def _matching_objects(
    values: list[Any],
    *,
    is_run: bool,
    promotion_id: str,
    destination_model_name: str,
    destination_experiment_id: str,
) -> list[_RemoteObject]:
    matches: list[_RemoteObject] = []
    for value in values:
        tags = _tags(value, is_run=is_run)
        if tags is None or tags.get(TAG_PROMOTION_ID) != promotion_id:
            continue
        if not is_run:
            remote_name = getattr(value, "name", destination_model_name)
            if str(remote_name) != destination_model_name:
                continue
        run_id = str(
            getattr(getattr(value, "info", None), "run_id", "")
            if is_run
            else getattr(value, "run_id", "")
        )
        model_version = None if is_run else str(getattr(value, "version", ""))
        if not run_id or (model_version is not None and not model_version.isdigit()):
            raise _promotion_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                message="destination promotion has invalid remote identifiers",
                destination_model_name=destination_model_name,
                destination_experiment_id=destination_experiment_id,
                run_id=run_id or None,
                model_version=model_version or None,
            )
        attempt_id, attempt_kind, identity = _parse_identity(
            tags,
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
            run_id=run_id,
            model_version=model_version,
        )
        matches.append(
            _RemoteObject(value, tags, attempt_id, attempt_kind, identity)
        )
    return matches


def _common_identity(
    objects: list[_RemoteObject],
    *,
    destination_model_name: str,
    destination_experiment_id: str,
) -> _ManifestIdentity | None:
    identities = {item.identity for item in objects}
    if len(identities) > 1:
        raise _promotion_error(
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination promotion has conflicting manifest identities",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
        )
    return next(iter(identities), None)


def _decision(
    action: ReconciliationAction,
    *,
    identity: _ManifestIdentity | None,
    prior_attempts: list[PriorAttempt],
    selected: _RemoteObject | None = None,
    model_version: str | None = None,
    stale_run_ids: tuple[str, ...] = (),
) -> ReconciliationDecision:
    run_id = None
    if selected is not None:
        run_id = str(
            getattr(getattr(selected.value, "info", None), "run_id", "")
            or getattr(selected.value, "run_id", "")
        )
    return ReconciliationDecision(
        action=action,
        run_id=run_id or None,
        model_version=model_version,
        attempt_id=selected.attempt_id if selected is not None else None,
        attempt_kind=selected.attempt_kind if selected is not None else None,
        manifest_sha256=identity.sha256 if identity is not None else None,
        manifest_schema_version=(
            identity.schema_version if identity is not None else None
        ),
        manifest_package_version=(
            identity.package_version if identity is not None else None
        ),
        manifest_created_at=identity.created_at if identity is not None else None,
        prior_attempts=tuple(prior_attempts),
        stale_run_ids=stale_run_ids,
    )


def finalize_stale_running_runs(
    connection: WorkspaceConnection, stale_run_ids: tuple[str, ...]
) -> None:
    """Best-effort finalize stale runs after bundle identity is verified."""
    for run_id in stale_run_ids:
        try:
            call_with_retry(
                lambda run_id=run_id: connection.mlflow_client.set_terminated(
                    run_id, status="FAILED"
                )
            )
        except Exception:
            # This best-effort update is not allowed to erase the diagnostic.
            pass


def decide_reconciliation(
    *,
    connection: WorkspaceConnection,
    destination_model_name: str,
    destination_experiment_id: str,
    promotion_id: str,
    force_new_version: bool,
) -> ReconciliationDecision:
    """Inspect all prior remote attempts and choose the only safe next action."""
    version_values = _search_versions(
        connection=connection,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
    )
    run_values = _search_runs(
        connection=connection,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
        promotion_id=promotion_id,
    )
    versions = _matching_objects(
        version_values,
        is_run=False,
        promotion_id=promotion_id,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
    )
    runs = _matching_objects(
        run_values,
        is_run=True,
        promotion_id=promotion_id,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
    )
    identity = _common_identity(
        versions + runs,
        destination_model_name=destination_model_name,
        destination_experiment_id=destination_experiment_id,
    )

    ready: list[_RemoteObject] = []
    pending: list[_RemoteObject] = []
    prior_attempts: list[PriorAttempt] = []
    for item in versions:
        status = str(getattr(item.value, "status", ""))
        if status == "READY":
            ready.append(item)
        elif status == "PENDING_REGISTRATION":
            pending.append(item)
        elif status == "FAILED_REGISTRATION":
            prior_attempts.append(
                PriorAttempt(
                    item.attempt_id,
                    str(item.value.run_id),
                    str(item.value.version),
                    status,
                )
            )
        else:
            raise _promotion_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                message="destination promotion has an unknown model version state",
                destination_model_name=destination_model_name,
                destination_experiment_id=destination_experiment_id,
                run_id=str(item.value.run_id),
                model_version=str(item.value.version),
            )

    version_run_ids = {str(item.value.run_id) for item in versions}
    active_version_run_ids = {str(item.value.run_id) for item in ready + pending}
    resumable_runs: list[_RemoteObject] = []
    incomplete_runs: list[_RemoteObject] = []
    for item in runs:
        run_id = str(item.value.info.run_id)
        run_status = str(getattr(item.value.info, "status", ""))
        transfer_state = str(item.tags.get(TAG_TRANSFER_STATE, ""))
        fully_verified = run_status == "FINISHED" and transfer_state == "VERIFIED"
        if run_id in active_version_run_ids and not fully_verified:
            raise _promotion_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                message="destination model version has conflicting run state",
                destination_model_name=destination_model_name,
                destination_experiment_id=destination_experiment_id,
                run_id=run_id,
            )
        if fully_verified and run_id not in version_run_ids:
            resumable_runs.append(item)
        elif not fully_verified:
            incomplete_runs.append(item)
            if run_id not in version_run_ids:
                prior_attempts.append(
                    PriorAttempt(
                        item.attempt_id,
                        run_id,
                        None,
                        transfer_state or run_status,
                    )
                )

    requested_kind = "forced" if force_new_version else "normal"
    reusable_ready = [item for item in ready if item.attempt_kind == "normal"]
    resumable_pending = [
        item for item in pending if item.attempt_kind == requested_kind
    ]
    resumable_runs = [
        item for item in resumable_runs if item.attempt_kind == requested_kind
    ]

    if not force_new_version and reusable_ready:
        selected = max(
            reusable_ready, key=lambda item: int(item.value.version)
        )
        return _decision(
            ReconciliationAction.REUSE_READY,
            identity=identity,
            prior_attempts=prior_attempts,
            selected=selected,
            model_version=str(selected.value.version),
        )

    if len(resumable_pending) > 1:
        raise _promotion_error(
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="multiple pending destination model versions were found",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
        )
    if resumable_pending:
        selected = resumable_pending[0]
        return _decision(
            ReconciliationAction.RESUME_PENDING,
            identity=identity,
            prior_attempts=prior_attempts,
            selected=selected,
            model_version=str(selected.value.version),
        )

    if len(resumable_runs) > 1:
        raise _promotion_error(
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="multiple verified destination runs lack a visible model version",
            destination_model_name=destination_model_name,
            destination_experiment_id=destination_experiment_id,
        )
    if resumable_runs:
        # Registration owns create-issued/owner arbitration. These markers must
        # never turn a verified versionless run into a second default attempt.
        return _decision(
            ReconciliationAction.RESUME_RUN,
            identity=identity,
            prior_attempts=prior_attempts,
            selected=resumable_runs[0],
        )

    stale_run_ids = tuple(
        str(item.value.info.run_id)
        for item in incomplete_runs
        if str(getattr(item.value.info, "status", "")) == "RUNNING"
    )
    return _decision(
        ReconciliationAction.START_NEW,
        identity=identity,
        prior_attempts=prior_attempts,
        stale_run_ids=stale_run_ids,
    )
