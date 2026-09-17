"""Create, reconcile, and verify destination registered-model versions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Any, Callable
import uuid

from mlflow.artifacts import download_artifacts

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.filters import mlflow_filter_literal
from model_artifact_promoter.manifest import TransferBundle, verify_tree
from model_artifact_promoter.models import PromotionRequest, SourceReference
from model_artifact_promoter.provenance import (
    PARAM_REGISTRATION_CREATE_OWNER,
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_REGISTRATION_CREATE_ISSUED,
    provenance_tags,
)
from model_artifact_promoter.retry import call_with_retry, is_transient_exception


_POLL_DELAY_SECONDS = 1.0
REGISTRATION_CREATE_OWNER_PARAM = PARAM_REGISTRATION_CREATE_OWNER


@dataclass(frozen=True)
class RegisteredDestination:
    model_name: str
    model_version: str
    run_id: str


def _source_from_bundle(bundle: TransferBundle) -> SourceReference:
    value = bundle.manifest.source
    return SourceReference(
        workspace_id=int(value["workspace_id"]),
        host=str(value["host"]),
        model_name=str(value["model_name"]),
        model_version=str(value["model_version"]),
        run_id=str(value["run_id"]),
    )


def _version_tags(
    bundle: TransferBundle,
    *,
    attempt_id: str,
    forced: bool,
) -> dict[str, str]:
    tags = {
        str(key): str(value)
        for key, value in bundle.manifest.metadata["model_version_tags"].items()
    }
    tags.update(
        provenance_tags(
            source=_source_from_bundle(bundle),
            promotion_id=bundle.manifest.promotion_id,
            attempt_id=attempt_id,
            manifest_sha256=bundle.manifest_sha256,
            manifest_schema_version=bundle.manifest.schema_version,
            package_version=bundle.manifest.package_version,
            promotion_timestamp=bundle.manifest.created_at,
            forced=forced,
        )
    )
    return tags


def _provenance_tags(
    bundle: TransferBundle,
    *,
    attempt_id: str,
    forced: bool,
) -> dict[str, str]:
    return provenance_tags(
        source=_source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id=attempt_id,
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=forced,
    )


def _resources(
    bundle: TransferBundle,
    *,
    destination_run_id: str | None,
    model_name: str,
    model_version: str | None = None,
) -> PartialResources:
    source = _source_from_bundle(bundle)
    return PartialResources(
        source_workspace_id=source.workspace_id,
        source_model_name=source.model_name,
        source_model_version=source.model_version,
        source_run_id=source.run_id,
        destination_run_id=destination_run_id,
        destination_model_name=model_name,
        destination_model_version=model_version,
        transfer_dir=bundle.root,
    )


def _error(
    *,
    bundle: TransferBundle,
    code: PromotionErrorCode,
    message: str,
    retryable: bool,
    destination_run_id: str | None,
    model_name: str,
    model_version: str | None = None,
    cause: Exception | None = None,
    phase: PromotionPhase = PromotionPhase.REGISTRATION,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=phase,
        message=message,
        retryable=retryable,
        resources=_resources(
            bundle,
            destination_run_id=destination_run_id,
            model_name=model_name,
            model_version=model_version,
        ),
        cause=cause,
    )


def _status_code(error: Exception) -> int | None:
    getter = getattr(error, "get_http_status_code", None)
    if callable(getter):
        value = getter()
        return value if isinstance(value, int) else None
    value = getattr(error, "status_code", None)
    if isinstance(value, int):
        return value
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _matches_provenance(
    model_version: Any,
    *,
    expected_run_id: str,
    expected_tags: Mapping[str, str],
) -> bool:
    if str(getattr(model_version, "run_id", "")) != expected_run_id:
        return False
    actual_tags = getattr(model_version, "tags", None)
    if not isinstance(actual_tags, Mapping):
        return False
    return all(actual_tags.get(key) == value for key, value in expected_tags.items())


def _search_exact_versions(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    model_name: str,
    expected_run_id: str,
    expected_tags: Mapping[str, str],
    sleep: Callable[[float], None],
) -> list[Any]:
    try:
        versions: list[Any] = []
        page_token: str | None = None
        while True:
            page = call_with_retry(
                lambda page_token=page_token: connection.mlflow_client.search_model_versions(
                    filter_string=f"name = {mlflow_filter_literal(model_name)}",
                    max_results=100,
                    page_token=page_token,
                ),
                sleep=sleep,
            )
            versions.extend(page)
            next_token = getattr(page, "token", None)
            page_token = next_token if isinstance(next_token, str) else None
            if not page_token:
                break
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination model version reconciliation failed",
            retryable=is_transient_exception(error),
            destination_run_id=expected_run_id,
            model_name=model_name,
            cause=error,
        ) from error
    return [
        item
        for item in versions
        if _matches_provenance(
            item,
            expected_run_id=expected_run_id,
            expected_tags=expected_tags,
        )
    ]


def _one_reconciled_version(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    model_name: str,
    expected_run_id: str,
    expected_tags: Mapping[str, str],
    sleep: Callable[[float], None],
    create_error: Exception | None = None,
) -> Any | None:
    matches = _search_exact_versions(
        bundle=bundle,
        connection=connection,
        model_name=model_name,
        expected_run_id=expected_run_id,
        expected_tags=expected_tags,
        sleep=sleep,
    )
    if len(matches) > 1:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="multiple destination model versions have the same provenance",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            cause=create_error,
        ) from create_error
    return matches[0] if matches else None


def _read_version(
    connection: WorkspaceConnection,
    model_name: str,
    model_version: str,
    *,
    sleep: Callable[[float], None],
) -> Any:
    return call_with_retry(
        lambda: connection.mlflow_client.get_model_version(
            model_name, model_version
        ),
        sleep=sleep,
    )


def _read_run(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run_id: str,
    model_name: str,
    model_version: str | None,
    sleep: Callable[[float], None],
) -> Any:
    try:
        return call_with_retry(
            lambda: connection.mlflow_client.get_run(run_id),
            sleep=sleep,
        )
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination promotion run could not be read",
            retryable=is_transient_exception(error),
            destination_run_id=run_id,
            model_name=model_name,
            model_version=model_version,
            cause=error,
        ) from error


def _registration_create_was_issued(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run_id: str,
    model_name: str,
    attempt_id: str,
    sleep: Callable[[float], None],
) -> bool:
    run = _read_run(
        bundle=bundle,
        connection=connection,
        run_id=run_id,
        model_name=model_name,
        model_version=None,
        sleep=sleep,
    )
    tags = getattr(getattr(run, "data", None), "tags", None)
    if not isinstance(tags, Mapping):
        return False
    issued_for = tags.get(TAG_REGISTRATION_CREATE_ISSUED)
    if issued_for is None:
        return False
    if issued_for != attempt_id:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination run has conflicting registration create state",
            retryable=False,
            destination_run_id=run_id,
            model_name=model_name,
        )
    return True


def _mark_registration_create_issued(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run_id: str,
    model_name: str,
    attempt_id: str,
    sleep: Callable[[float], None],
) -> None:
    try:
        call_with_retry(
            lambda: connection.mlflow_client.set_tag(
                run_id,
                TAG_REGISTRATION_CREATE_ISSUED,
                attempt_id,
                synchronous=True,
            ),
            sleep=sleep,
        )
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination run registration create state could not be recorded",
            retryable=is_transient_exception(error),
            destination_run_id=run_id,
            model_name=model_name,
            cause=error,
        ) from error


def _owner_from_run(run: Any) -> str | None:
    params = getattr(getattr(run, "data", None), "params", None)
    if not isinstance(params, Mapping):
        return None
    value = params.get(REGISTRATION_CREATE_OWNER_PARAM)
    return value if isinstance(value, str) and value else None


def _claim_registration_create_owner(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run_id: str,
    model_name: str,
    owner_token: str,
    sleep: Callable[[float], None],
) -> bool:
    run = _read_run(
        bundle=bundle,
        connection=connection,
        run_id=run_id,
        model_name=model_name,
        model_version=None,
        sleep=sleep,
    )
    if _owner_from_run(run) is not None:
        return False

    claim_error: Exception | None = None
    try:
        connection.mlflow_client.log_param(
            run_id,
            REGISTRATION_CREATE_OWNER_PARAM,
            owner_token,
            synchronous=True,
        )
    except Exception as error:
        claim_error = error

    try:
        stored_owner = _owner_from_run(
            _read_run(
                bundle=bundle,
                connection=connection,
                run_id=run_id,
                model_name=model_name,
                model_version=None,
                sleep=sleep,
            )
        )
    except PromotionError as reread_error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination run registration create owner could not be verified",
            retryable=True,
            destination_run_id=run_id,
            model_name=model_name,
            cause=claim_error or reread_error,
        ) from reread_error

    if stored_owner == owner_token:
        return True
    if stored_owner is not None:
        return False
    if claim_error is not None:
        status = _status_code(claim_error)
        code = (
            PromotionErrorCode.AUTHENTICATION_FAILED
            if status == 401
            else PromotionErrorCode.PERMISSION_DENIED
            if status == 403
            else PromotionErrorCode.REGISTRATION_FAILED
        )
        raise _error(
            bundle=bundle,
            code=code,
            message="destination run registration create owner could not be recorded",
            retryable=is_transient_exception(claim_error),
            destination_run_id=run_id,
            model_name=model_name,
            cause=claim_error,
        ) from claim_error
    raise _error(
        bundle=bundle,
        code=PromotionErrorCode.REGISTRATION_FAILED,
        message="destination run registration create owner was not persisted",
        retryable=True,
        destination_run_id=run_id,
        model_name=model_name,
    )


def _verify_ready_version(
    *,
    bundle: TransferBundle,
    current: Any,
    expected_run_id: str,
    expected_tags: Mapping[str, str],
    request: PromotionRequest,
    connection: WorkspaceConnection,
    downloader: Callable[..., str],
    sleep: Callable[[float], None],
) -> RegisteredDestination:
    client = connection.mlflow_client
    model_name = request.destination_model_name
    model_version = str(current.version)
    if str(getattr(current, "run_id", "")) != expected_run_id:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination model version points to a different run",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )

    actual_tags = getattr(current, "tags", None)
    if not isinstance(actual_tags, Mapping):
        actual_tags = {}
    attempt_id = expected_tags[TAG_ATTEMPT_ID]
    attempt_kind = expected_tags.get(TAG_ATTEMPT_KIND)
    if attempt_kind not in {"normal", "forced"}:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination model version has invalid attempt provenance",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )
    immutable_provenance = _provenance_tags(
        bundle,
        attempt_id=attempt_id,
        forced=attempt_kind == "forced",
    )
    if any(
        key in actual_tags and actual_tags.get(key) != value
        for key, value in immutable_provenance.items()
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination model version provenance conflicts with the bundle",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )
    repaired = False
    try:
        for key, value in sorted(expected_tags.items()):
            if actual_tags.get(key) != value:
                call_with_retry(
                    lambda key=key, value=value: client.set_model_version_tag(
                        name=model_name,
                        version=model_version,
                        key=key,
                        value=value,
                    ),
                    sleep=sleep,
                )
                repaired = True

        expected_description = bundle.manifest.metadata.get(
            "model_version_description"
        )
        if getattr(current, "description", None) != expected_description:
            call_with_retry(
                lambda: client.update_model_version(
                    name=model_name,
                    version=model_version,
                    description=expected_description,
                ),
                sleep=sleep,
            )
            repaired = True
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination model version metadata repair failed",
            retryable=is_transient_exception(error),
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            cause=error,
        ) from error

    if repaired:
        try:
            current = _read_version(
                connection, model_name, model_version, sleep=sleep
            )
        except Exception as error:
            raise _error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_FAILED,
                message="repaired destination model version could not be read",
                retryable=is_transient_exception(error),
                destination_run_id=expected_run_id,
                model_name=model_name,
                model_version=model_version,
                cause=error,
            ) from error

    if str(getattr(current, "status", "")) != "READY" or not _matches_provenance(
        current,
        expected_run_id=expected_run_id,
        expected_tags=expected_tags,
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination model version metadata verification failed",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )
    if getattr(current, "description", None) != bundle.manifest.metadata.get(
        "model_version_description"
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination model version description verification failed",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )

    try:
        with tempfile.TemporaryDirectory(
            prefix="model-artifact-promoter-version-verify-"
        ) as verification_dir:
            artifact_uri = call_with_retry(
                lambda: client.get_model_version_download_uri(
                    model_name, model_version
                ),
                sleep=sleep,
            )
            downloaded = call_with_retry(
                lambda: downloader(
                    artifact_uri=artifact_uri,
                    dst_path=verification_dir,
                    tracking_uri=client.tracking_uri,
                ),
                sleep=sleep,
            )
            try:
                verify_tree(Path(downloaded), bundle.manifest.files)
            except Exception as error:
                raise _error(
                    bundle=bundle,
                    code=PromotionErrorCode.CHECKSUM_MISMATCH,
                    message="registered model artifact verification failed",
                    retryable=False,
                    destination_run_id=expected_run_id,
                    model_name=model_name,
                    model_version=model_version,
                    cause=error,
                    phase=PromotionPhase.VERIFICATION,
                ) from error
    except PromotionError:
        raise
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED,
            message="registered model artifact download failed",
            retryable=is_transient_exception(error),
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
            cause=error,
            phase=PromotionPhase.VERIFICATION,
        ) from error

    return RegisteredDestination(model_name, model_version, expected_run_id)


def _poll_and_verify(
    *,
    bundle: TransferBundle,
    initial: Any | None,
    model_version: str,
    expected_run_id: str,
    expected_tags: Mapping[str, str],
    request: PromotionRequest,
    connection: WorkspaceConnection,
    downloader: Callable[..., str],
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> RegisteredDestination:
    model_name = request.destination_model_name
    started = monotonic()
    deadline = started + request.registration_timeout_seconds
    current = initial

    def raise_timeout() -> None:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_TIMEOUT,
            message="destination model version registration timed out",
            retryable=True,
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=model_version,
        )

    while True:
        if monotonic() >= deadline:
            raise_timeout()
        if current is None:
            try:
                current = connection.mlflow_client.get_model_version(
                    model_name, model_version
                )
            except Exception as error:
                if is_transient_exception(error):
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise_timeout()
                    sleep(min(_POLL_DELAY_SECONDS, remaining))
                    continue
                raise _error(
                    bundle=bundle,
                    code=PromotionErrorCode.REGISTRATION_FAILED,
                    message="destination model version lookup failed",
                    retryable=is_transient_exception(error),
                    destination_run_id=expected_run_id,
                    model_name=model_name,
                    model_version=model_version,
                    cause=error,
                ) from error

        if monotonic() >= deadline:
            raise_timeout()

        if str(getattr(current, "run_id", "")) != expected_run_id:
            raise _error(
                bundle=bundle,
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                message="destination model version points to a different run",
                retryable=False,
                destination_run_id=expected_run_id,
                model_name=model_name,
                model_version=model_version,
                phase=PromotionPhase.VERIFICATION,
            )

        status = str(getattr(current, "status", ""))
        if status == "READY":
            return _verify_ready_version(
                bundle=bundle,
                current=current,
                expected_run_id=expected_run_id,
                expected_tags=expected_tags,
                request=request,
                connection=connection,
                downloader=downloader,
                sleep=sleep,
            )
        if status == "FAILED_REGISTRATION":
            raise _error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_FAILED,
                message="destination model version registration failed",
                retryable=False,
                destination_run_id=expected_run_id,
                model_name=model_name,
                model_version=model_version,
            )
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise_timeout()
        sleep(min(_POLL_DELAY_SECONDS, remaining))
        current = None


def resume_and_verify(
    *,
    bundle: TransferBundle,
    model_version: str,
    expected_run_id: str,
    request: PromotionRequest,
    connection: WorkspaceConnection,
    downloader: Callable[..., str] = download_artifacts,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> RegisteredDestination:
    """Wait for and verify an already-created version; never create a version."""
    model_name = request.destination_model_name
    attempt_id, forced = _attempt_identity_for_resume(
        bundle=bundle,
        connection=connection,
        expected_run_id=expected_run_id,
        request=request,
        model_version=str(model_version),
        sleep=sleep,
    )
    tags = _version_tags(
        bundle,
        attempt_id=attempt_id,
        forced=forced,
    )
    return _poll_and_verify(
        bundle=bundle,
        initial=None,
        model_version=str(model_version),
        expected_run_id=expected_run_id,
        expected_tags=tags,
        request=request,
        connection=connection,
        downloader=downloader,
        sleep=sleep,
        monotonic=monotonic,
    )


def _attempt_identity_for_resume(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    expected_run_id: str,
    request: PromotionRequest,
    model_version: str,
    sleep: Callable[[float], None],
) -> tuple[str, bool]:
    run = _read_run(
        bundle=bundle,
        connection=connection,
        run_id=expected_run_id,
        model_name=request.destination_model_name,
        model_version=model_version,
        sleep=sleep,
    )
    run_tags = getattr(getattr(run, "data", None), "tags", None)
    if not isinstance(run_tags, Mapping):
        run_tags = {}
    attempt_id = run_tags.get(TAG_ATTEMPT_ID)
    attempt_kind = run_tags.get(TAG_ATTEMPT_KIND)
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or attempt_kind not in {"normal", "forced"}
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination promotion run has no attempt identity",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=request.destination_model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )
    expected_run_tags = _provenance_tags(
        bundle,
        attempt_id=attempt_id,
        forced=attempt_kind == "forced",
    )
    if any(run_tags.get(key) != value for key, value in expected_run_tags.items()):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="destination promotion run provenance does not match the bundle",
            retryable=False,
            destination_run_id=expected_run_id,
            model_name=request.destination_model_name,
            model_version=model_version,
            phase=PromotionPhase.VERIFICATION,
        )
    return attempt_id, attempt_kind == "forced"


def verify_existing_ready_version(
    *,
    bundle: TransferBundle,
    model_version: str,
    expected_run_id: str,
    request: PromotionRequest,
    connection: WorkspaceConnection,
    downloader: Callable[..., str] = download_artifacts,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> RegisteredDestination:
    """Verify and repair an existing version without creating another version."""
    return resume_and_verify(
        bundle=bundle,
        model_version=model_version,
        expected_run_id=expected_run_id,
        request=request,
        connection=connection,
        downloader=downloader,
        sleep=sleep,
        monotonic=monotonic,
    )


def register_and_verify(
    *,
    bundle: TransferBundle,
    destination_run: DestinationRun,
    request: PromotionRequest,
    connection: WorkspaceConnection,
    downloader: Callable[..., str] = download_artifacts,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> RegisteredDestination:
    """Create one destination version, or reconcile it, then verify it."""
    model_name = request.destination_model_name
    tags = _version_tags(
        bundle,
        attempt_id=destination_run.attempt_id,
        forced=destination_run.forced,
    )
    identity_tags = _provenance_tags(
        bundle,
        attempt_id=destination_run.attempt_id,
        forced=destination_run.forced,
    )
    existing = _one_reconciled_version(
        bundle=bundle,
        connection=connection,
        model_name=model_name,
        expected_run_id=destination_run.run_id,
        expected_tags=identity_tags,
        sleep=sleep,
    )
    if existing is not None:
        return _poll_and_verify(
            bundle=bundle,
            initial=existing,
            model_version=str(existing.version),
            expected_run_id=destination_run.run_id,
            expected_tags=tags,
            request=request,
            connection=connection,
            downloader=downloader,
            sleep=sleep,
            monotonic=monotonic,
        )

    if _registration_create_was_issued(
        bundle=bundle,
        connection=connection,
        run_id=destination_run.run_id,
        model_name=model_name,
        attempt_id=destination_run.attempt_id,
        sleep=sleep,
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message=(
                "destination model version creation was already issued for "
                "this attempt and no matching version is visible"
            ),
            retryable=True,
            destination_run_id=destination_run.run_id,
            model_name=model_name,
        )

    owner_token = uuid.uuid4().hex
    if not _claim_registration_create_owner(
        bundle=bundle,
        connection=connection,
        run_id=destination_run.run_id,
        model_name=model_name,
        owner_token=owner_token,
        sleep=sleep,
    ):
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message=(
                "destination model version creation is owned by another "
                "invocation and no matching version is visible"
            ),
            retryable=True,
            destination_run_id=destination_run.run_id,
            model_name=model_name,
        )

    _mark_registration_create_issued(
        bundle=bundle,
        connection=connection,
        run_id=destination_run.run_id,
        model_name=model_name,
        attempt_id=destination_run.attempt_id,
        sleep=sleep,
    )

    try:
        created = connection.mlflow_client.create_model_version(
            name=model_name,
            source=f"runs:/{destination_run.run_id}/model",
            run_id=destination_run.run_id,
            tags=tags,
            description=bundle.manifest.metadata.get("model_version_description"),
            await_creation_for=0,
        )
    except Exception as create_error:
        if not is_transient_exception(create_error):
            status = _status_code(create_error)
            code = (
                PromotionErrorCode.AUTHENTICATION_FAILED
                if status == 401
                else PromotionErrorCode.PERMISSION_DENIED
                if status == 403
                else PromotionErrorCode.REGISTRATION_FAILED
            )
            raise _error(
                bundle=bundle,
                code=code,
                message="destination model version creation failed",
                retryable=False,
                destination_run_id=destination_run.run_id,
                model_name=model_name,
                cause=create_error,
            ) from create_error
        created = _one_reconciled_version(
            bundle=bundle,
            connection=connection,
            model_name=model_name,
            expected_run_id=destination_run.run_id,
            expected_tags=identity_tags,
            sleep=sleep,
            create_error=create_error,
        )
        if created is None:
            raise _error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_FAILED,
                message=(
                    "destination model version creation was ambiguous and no "
                    "matching version is visible"
                ),
                retryable=True,
                destination_run_id=destination_run.run_id,
                model_name=model_name,
                cause=create_error,
            ) from create_error

    return _poll_and_verify(
        bundle=bundle,
        initial=created,
        model_version=str(created.version),
        expected_run_id=destination_run.run_id,
        expected_tags=tags,
        request=request,
        connection=connection,
        downloader=downloader,
        sleep=sleep,
        monotonic=monotonic,
    )
