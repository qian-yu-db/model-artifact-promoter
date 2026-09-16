"""Create, reconcile, and verify destination registered-model versions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

from mlflow.artifacts import download_artifacts

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.manifest import TransferBundle, verify_tree
from model_artifact_promoter.models import PromotionRequest, SourceReference
from model_artifact_promoter.provenance import TAG_ATTEMPT_ID, provenance_tags
from model_artifact_promoter.retry import call_with_retry, is_transient_exception


_POLL_DELAY_SECONDS = 1.0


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


def _filter_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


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
        versions = call_with_retry(
            lambda: connection.mlflow_client.search_model_versions(
                filter_string=f"name = '{_filter_value(model_name)}'",
                max_results=100,
            ),
            sleep=sleep,
        )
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
        artifact_uri = call_with_retry(
            lambda: client.get_model_version_download_uri(
                model_name, model_version
            ),
            sleep=sleep,
        )
        downloaded = call_with_retry(
            lambda: downloader(
                artifact_uri=artifact_uri,
                tracking_uri=client.tracking_uri,
            ),
            sleep=sleep,
        )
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
    current = initial
    while True:
        if current is None:
            try:
                current = _read_version(
                    connection, model_name, model_version, sleep=sleep
                )
            except Exception as error:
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
        if monotonic() - started > request.registration_timeout_seconds:
            raise _error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_TIMEOUT,
                message="destination model version registration timed out",
                retryable=True,
                destination_run_id=expected_run_id,
                model_name=model_name,
                model_version=model_version,
            )
        sleep(_POLL_DELAY_SECONDS)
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
    try:
        current = _read_version(
            connection, model_name, str(model_version), sleep=sleep
        )
    except Exception as error:
        raise _error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination model version lookup failed",
            retryable=is_transient_exception(error),
            destination_run_id=expected_run_id,
            model_name=model_name,
            model_version=str(model_version),
            cause=error,
        ) from error
    tags = _version_tags(
        bundle,
        attempt_id=_attempt_id_for_resume(
            current=current,
            connection=connection,
            expected_run_id=expected_run_id,
        ),
        forced=request.force_new_version,
    )
    return _poll_and_verify(
        bundle=bundle,
        initial=current,
        model_version=str(model_version),
        expected_run_id=expected_run_id,
        expected_tags=tags,
        request=request,
        connection=connection,
        downloader=downloader,
        sleep=sleep,
        monotonic=monotonic,
    )


def _attempt_id_for_resume(
    *,
    current: Any,
    connection: WorkspaceConnection,
    expected_run_id: str,
) -> str:
    actual_tags = getattr(current, "tags", {}) or {}
    attempt_id = actual_tags.get(TAG_ATTEMPT_ID)
    if isinstance(attempt_id, str) and attempt_id:
        return attempt_id
    try:
        run = connection.mlflow_client.get_run(expected_run_id)
        attempt_id = run.data.tags.get(TAG_ATTEMPT_ID)
    except Exception:
        attempt_id = None
    return attempt_id if isinstance(attempt_id, str) and attempt_id else "attempt-1"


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
        forced=request.force_new_version,
    )
    identity_tags = _provenance_tags(
        bundle,
        attempt_id=destination_run.attempt_id,
        forced=request.force_new_version,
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
