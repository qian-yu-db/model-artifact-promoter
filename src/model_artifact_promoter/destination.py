"""Verified destination-run transfer and registered-model creation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Iterable, Sequence, TypeVar

from mlflow.entities import Metric, Param, RunTag

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.filters import mlflow_filter_literal
from model_artifact_promoter.manifest import TransferBundle, verify_tree
from model_artifact_promoter.metadata import (
    MetricRecord,
    SelectedMetadata,
    assert_run_metadata_matches,
)
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_ATTEMPT_KIND,
    TAG_TRANSFER_STATE,
    provenance_tags,
)
from model_artifact_promoter.retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    call_with_retry,
    is_transient_exception,
)


_BATCH_SIZE = 100
_SAFE_ATTEMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_T = TypeVar("_T")


@dataclass(frozen=True)
class DestinationRun:
    experiment_id: str
    run_id: str
    attempt_id: str
    forced: bool = False


def _source_from_bundle(bundle: TransferBundle) -> SourceReference:
    source = bundle.manifest.source
    return SourceReference(
        workspace_id=int(source["workspace_id"]),
        host=str(source["host"]),
        model_name=str(source["model_name"]),
        model_version=str(source["model_version"]),
        run_id=str(source["run_id"]),
    )


def _selected_metadata(bundle: TransferBundle) -> SelectedMetadata:
    value = bundle.manifest.metadata
    metrics = {
        str(key): tuple(MetricRecord(**dict(point)) for point in points)
        for key, points in value["metrics"].items()
    }
    return SelectedMetadata(
        params=dict(value["params"]),
        metrics=metrics,
        run_tags=dict(value["run_tags"]),
        model_version_tags=dict(value["model_version_tags"]),
        registered_model_description=value.get("registered_model_description"),
        model_version_description=value.get("model_version_description"),
    )


def _provenance(
    bundle: TransferBundle, *, attempt_id: str, forced: bool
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
    experiment_id: str | None = None,
    run_id: str | None = None,
    model_name: str | None = None,
) -> PartialResources:
    source = _source_from_bundle(bundle)
    return PartialResources(
        source_workspace_id=source.workspace_id,
        source_model_name=source.model_name,
        source_model_version=source.model_version,
        source_run_id=source.run_id,
        destination_experiment_id=experiment_id,
        destination_run_id=run_id,
        destination_model_name=model_name,
        transfer_dir=bundle.root,
    )


def _destination_error(
    *,
    bundle: TransferBundle,
    code: PromotionErrorCode,
    message: str,
    retryable: bool,
    experiment_id: str | None = None,
    run_id: str | None = None,
    model_name: str | None = None,
    cause: Exception | None = None,
    phase: PromotionPhase = PromotionPhase.DESTINATION_WRITE,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=phase,
        message=message,
        retryable=retryable,
        resources=_resources(
            bundle,
            experiment_id=experiment_id,
            run_id=run_id,
            model_name=model_name,
        ),
        cause=cause,
    )


def _status_code(error: Exception) -> int | None:
    getter = getattr(error, "get_http_status_code", None)
    if callable(getter):
        status = getter()
        if isinstance(status, int):
            return status
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _error_code(error: Exception) -> str | None:
    value = getattr(error, "error_code", None)
    return str(value) if value is not None else None


def _is_not_found(error: Exception) -> bool:
    return _status_code(error) == 404 or _error_code(error) == "RESOURCE_DOES_NOT_EXIST"


def _is_already_exists(error: Exception) -> bool:
    return _status_code(error) == 409 or _error_code(error) == "RESOURCE_ALREADY_EXISTS"


def _chunks(values: Sequence[_T]) -> Iterable[Sequence[_T]]:
    for start in range(0, len(values), _BATCH_SIZE):
        yield values[start : start + _BATCH_SIZE]


def _run_tags(
    bundle: TransferBundle, *, attempt_id: str, forced: bool, transfer_state: str
) -> dict[str, str]:
    tags = dict(_selected_metadata(bundle).run_tags)
    tags.update(_provenance(bundle, attempt_id=attempt_id, forced=forced))
    tags[TAG_TRANSFER_STATE] = transfer_state
    return tags


def _metadata_entities(
    bundle: TransferBundle, *, attempt_id: str, forced: bool
) -> tuple[list[Param], list[Metric], list[RunTag]]:
    metadata = _selected_metadata(bundle)
    params = [Param(key, value) for key, value in sorted(metadata.params.items())]
    metrics = [
        Metric(point.key, point.value, point.timestamp, point.step)
        for key in sorted(metadata.metrics)
        for point in sorted(
            metadata.metrics[key],
            key=lambda item: (item.timestamp, item.step, item.value),
        )
    ]
    tags = [
        RunTag(key, value)
        for key, value in sorted(
            _run_tags(
                bundle,
                attempt_id=attempt_id,
                forced=forced,
                transfer_state="UPLOADING",
            ).items()
        )
    ]
    return params, metrics, tags


def _log_metadata(
    client: Any,
    run_id: str,
    *,
    params: Sequence[Param],
    metrics: Sequence[Metric],
    tags: Sequence[RunTag],
) -> None:
    for batch in _chunks(params):
        client.log_batch(
            run_id=run_id,
            metrics=[],
            params=list(batch),
            tags=[],
            synchronous=True,
        )
    for batch in _chunks(metrics):
        client.log_batch(
            run_id=run_id,
            metrics=list(batch),
            params=[],
            tags=[],
            synchronous=True,
        )
    for batch in _chunks(tags):
        client.log_batch(
            run_id=run_id,
            metrics=[],
            params=[],
            tags=list(batch),
            synchronous=True,
        )


def _assert_provenance(
    run: Any,
    *,
    expected: dict[str, str],
    transfer_state: str,
) -> None:
    actual_tags = run.data.tags
    mismatches = {
        key: actual_tags.get(key)
        for key, value in expected.items()
        if actual_tags.get(key) != value
    }
    if mismatches:
        raise AssertionError(f"destination run provenance does not match: {mismatches!r}")
    if actual_tags.get(TAG_TRANSFER_STATE) != transfer_state:
        raise AssertionError(
            "destination run transfer state does not match: "
            f"{actual_tags.get(TAG_TRANSFER_STATE)!r}"
        )


def _destination_run(run: Any, attempt_id: str, *, forced: bool) -> DestinationRun:
    return DestinationRun(
        experiment_id=str(run.info.experiment_id),
        run_id=str(run.info.run_id),
        attempt_id=attempt_id,
        forced=forced,
    )


def _complete_run_or_fallback(run: Any, fallback: Any | None) -> Any:
    data = getattr(run, "data", None)
    if isinstance(getattr(data, "params", None), Mapping) and isinstance(
        getattr(data, "tags", None), Mapping
    ):
        return run
    if fallback is not None:
        return fallback
    return run


def _reconcile_created_run(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    experiment_id: str,
    attempt_id: str,
    create_error: Exception,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> Any:
    client = connection.mlflow_client
    try:
        matches = call_with_retry(
            lambda: client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=(
                    f"tags.`{TAG_ATTEMPT_ID}` = "
                    f"{mlflow_filter_literal(attempt_id)}"
                ),
                max_results=2,
            ),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception as search_error:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_WRITE_FAILED,
            message="destination run creation outcome could not be reconciled",
            retryable=True,
            experiment_id=experiment_id,
            cause=create_error,
        ) from search_error
    if len(matches) > 1:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            message="multiple destination runs have the same attempt ID",
            retryable=False,
            experiment_id=experiment_id,
            cause=create_error,
        ) from create_error
    if not matches:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_WRITE_FAILED,
            message="destination run creation was ambiguous and no matching run is visible",
            retryable=True,
            experiment_id=experiment_id,
            cause=create_error,
        ) from create_error
    return matches[0]


def _create_run_once(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    experiment_id: str,
    attempt_id: str,
    forced: bool,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> Any:
    source = _source_from_bundle(bundle)
    tags = _run_tags(
        bundle,
        attempt_id=attempt_id,
        forced=forced,
        transfer_state="UPLOADING",
    )
    try:
        return connection.mlflow_client.create_run(
            experiment_id=experiment_id,
            tags=tags,
            run_name=(
                f"Promote {source.model_name} version {source.model_version} "
                f"to {bundle.manifest.destination['model_name']}"
            ),
        )
    except Exception as error:
        if is_transient_exception(error):
            return _reconcile_created_run(
                bundle=bundle,
                connection=connection,
                experiment_id=experiment_id,
                attempt_id=attempt_id,
                create_error=error,
                retry_policy=retry_policy,
                sleep=sleep,
            )
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_WRITE_FAILED,
            message="destination run creation failed",
            retryable=False,
            experiment_id=experiment_id,
            cause=error,
        ) from error


def mark_run_failed(
    connection: WorkspaceConnection,
    run_id: str,
    *,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
    preserve_verified_finish: bool = False,
) -> None:
    """Best-effort terminal marking that never hides the original failure."""
    try:
        try:
            current = call_with_retry(
                lambda: connection.mlflow_client.get_run(run_id),
                policy=retry_policy,
                sleep=sleep,
            )
        except Exception:
            current = None
        current_tags = getattr(getattr(current, "data", None), "tags", {})
        if preserve_verified_finish and (
            getattr(getattr(current, "info", None), "status", None) == "FINISHED"
            and isinstance(current_tags, Mapping)
            and current_tags.get(TAG_TRANSFER_STATE) == "VERIFIED"
        ):
            return
        call_with_retry(
            lambda: connection.mlflow_client.set_terminated(
                run_id, status="FAILED"
            ),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception:
        pass


def _read_run_with_retry(
    client: Any,
    run_id: str,
    *,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> Any:
    return call_with_retry(
        lambda: client.get_run(run_id),
        policy=retry_policy,
        sleep=sleep,
    )


def _set_verified_transfer_state(
    client: Any,
    run_id: str,
    *,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> Any:
    write_error: Exception | None = None
    try:
        call_with_retry(
            lambda: client.set_tag(
                run_id,
                TAG_TRANSFER_STATE,
                "VERIFIED",
                synchronous=True,
            ),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception as error:
        write_error = error

    try:
        run = _read_run_with_retry(
            client,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
        )
    except Exception:
        if write_error is not None:
            raise write_error
        raise
    tags = getattr(getattr(run, "data", None), "tags", None)
    if isinstance(tags, Mapping) and tags.get(TAG_TRANSFER_STATE) == "VERIFIED":
        return run
    if write_error is not None:
        raise write_error
    raise AssertionError("destination run VERIFIED transfer state was not persisted")


def _finish_run(
    client: Any,
    run_id: str,
    *,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> Any:
    write_error: Exception | None = None
    try:
        call_with_retry(
            lambda: client.set_terminated(run_id, status="FINISHED"),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception as error:
        write_error = error

    try:
        run = _read_run_with_retry(
            client,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
        )
    except Exception:
        if write_error is not None:
            raise write_error
        raise
    if getattr(getattr(run, "info", None), "status", None) == "FINISHED":
        return run
    if write_error is not None:
        raise write_error
    raise AssertionError("destination run FINISHED status was not persisted")


def _verify_run_values(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run: Any,
    attempt_id: str,
    forced: bool,
    transfer_state: str,
) -> None:
    assert_run_metadata_matches(
        connection.mlflow_client,
        run,
        _selected_metadata(bundle),
    )
    _assert_provenance(
        run,
        expected=_provenance(bundle, attempt_id=attempt_id, forced=forced),
        transfer_state=transfer_state,
    )


def write_destination_run(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    experiment_id: str,
    attempt_id: str,
    forced: bool,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> DestinationRun:
    """Create, populate, verify, and finish one destination run."""
    if not isinstance(attempt_id, str) or _SAFE_ATTEMPT_ID.fullmatch(attempt_id) is None:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.INVALID_INPUT,
            message="attempt ID contains unsupported characters",
            retryable=False,
            experiment_id=experiment_id,
        )
    created = _create_run_once(
        bundle=bundle,
        connection=connection,
        experiment_id=experiment_id,
        attempt_id=attempt_id,
        forced=forced,
        retry_policy=retry_policy,
        sleep=sleep,
    )
    run_id = str(created.info.run_id)
    client = connection.mlflow_client
    reconciled_run = created if hasattr(created, "data") else None
    stage = "metadata"
    try:
        params, metrics, tags = _metadata_entities(
            bundle, attempt_id=attempt_id, forced=forced
        )
        _log_metadata(
            client,
            run_id,
            params=params,
            metrics=metrics,
            tags=tags,
        )
        run = _complete_run_or_fallback(
            _read_run_with_retry(
                client,
                run_id,
                retry_policy=retry_policy,
                sleep=sleep,
            ),
            reconciled_run,
        )
        call_with_retry(
            lambda: assert_run_metadata_matches(
                client, run, _selected_metadata(bundle)
            ),
            policy=retry_policy,
            sleep=sleep,
        )

        stage = "upload"
        call_with_retry(
            lambda: client.log_artifacts(
                run_id, str(bundle.model_dir), artifact_path="model"
            ),
            policy=retry_policy,
            sleep=sleep,
        )

        with tempfile.TemporaryDirectory(
            prefix="model-artifact-promoter-run-verify-"
        ) as verification_dir:
            stage = "download"
            downloaded = call_with_retry(
                lambda: client.download_artifacts(
                    run_id,
                    "model",
                    dst_path=verification_dir,
                ),
                policy=retry_policy,
                sleep=sleep,
            )
            stage = "checksum"
            verify_tree(Path(downloaded), bundle.manifest.files)

        stage = "finalize"
        verified = _complete_run_or_fallback(
            _set_verified_transfer_state(
                client,
                run_id,
                retry_policy=retry_policy,
                sleep=sleep,
            ),
            reconciled_run,
        )
        call_with_retry(
            lambda: _verify_run_values(
                bundle=bundle,
                connection=connection,
                run=verified,
                attempt_id=attempt_id,
                forced=forced,
                transfer_state="VERIFIED",
            ),
            policy=retry_policy,
            sleep=sleep,
        )
        _finish_run(
            client,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
        )
        return DestinationRun(experiment_id, run_id, attempt_id, forced=forced)
    except PromotionError:
        mark_run_failed(
            connection,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
            preserve_verified_finish=stage == "finalize",
        )
        raise
    except Exception as error:
        mark_run_failed(
            connection,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
            preserve_verified_finish=stage == "finalize",
        )
        if stage == "metadata":
            code = PromotionErrorCode.METADATA_COPY_FAILED
            message = "destination run metadata transfer failed"
        elif stage == "upload":
            code = PromotionErrorCode.ARTIFACT_UPLOAD_FAILED
            message = "destination model artifact upload failed"
        elif stage == "download":
            code = PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED
            message = "destination run artifact verification download failed"
        elif stage == "checksum":
            code = PromotionErrorCode.CHECKSUM_MISMATCH
            message = "destination run artifact verification failed"
        else:
            code = PromotionErrorCode.DESTINATION_WRITE_FAILED
            message = "destination run finalization failed"
        raise _destination_error(
            bundle=bundle,
            code=code,
            message=message,
            retryable=(
                stage in {"metadata", "upload", "download", "finalize"}
                and is_transient_exception(error)
            ),
            experiment_id=experiment_id,
            run_id=run_id,
            cause=error,
        ) from error


def verify_destination_run(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    run_id: str,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> DestinationRun:
    """Reverify a finished destination run without repairing or recreating it."""
    client = connection.mlflow_client
    try:
        run = _read_run_with_retry(
            client,
            run_id,
            retry_policy=retry_policy,
            sleep=sleep,
        )
    except Exception as error:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.DESTINATION_WRITE_FAILED,
            message="destination promotion run could not be read",
            retryable=is_transient_exception(error),
            run_id=run_id,
            cause=error,
            phase=PromotionPhase.VERIFICATION,
        ) from error

    experiment_id = str(getattr(run.info, "experiment_id", "")) or None
    try:
        actual_tags = run.data.tags
        attempt_id = actual_tags.get(TAG_ATTEMPT_ID)
        attempt_kind = actual_tags.get(TAG_ATTEMPT_KIND)
        if not attempt_id or attempt_kind not in {"normal", "forced"}:
            raise AssertionError("destination run has invalid attempt provenance")
        call_with_retry(
            lambda: _verify_run_values(
                bundle=bundle,
                connection=connection,
                run=run,
                attempt_id=attempt_id,
                forced=attempt_kind == "forced",
                transfer_state="VERIFIED",
            ),
            policy=retry_policy,
            sleep=sleep,
        )
        if getattr(run.info, "status", None) != "FINISHED":
            raise AssertionError("destination run is not FINISHED")
    except Exception as error:
        raise _destination_error(
            bundle=bundle,
            code=(
                PromotionErrorCode.DESTINATION_WRITE_FAILED
                if is_transient_exception(error)
                else PromotionErrorCode.DESTINATION_CONFLICT
            ),
            message="destination run verification failed",
            retryable=is_transient_exception(error),
            experiment_id=experiment_id,
            run_id=run_id,
            cause=error,
            phase=PromotionPhase.VERIFICATION,
        ) from error

    try:
        with tempfile.TemporaryDirectory(
            prefix="model-artifact-promoter-run-verify-"
        ) as verification_dir:
            downloaded = call_with_retry(
                lambda: client.download_artifacts(
                    run_id,
                    "model",
                    dst_path=verification_dir,
                ),
                policy=retry_policy,
                sleep=sleep,
            )
            try:
                verify_tree(Path(downloaded), bundle.manifest.files)
            except Exception as error:
                raise _destination_error(
                    bundle=bundle,
                    code=PromotionErrorCode.DESTINATION_CONFLICT,
                    message="destination run artifact verification failed",
                    retryable=False,
                    experiment_id=experiment_id,
                    run_id=run_id,
                    cause=error,
                    phase=PromotionPhase.VERIFICATION,
                ) from error
    except PromotionError:
        raise
    except Exception as error:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED,
            message="destination run artifact verification download failed",
            retryable=is_transient_exception(error),
            experiment_id=experiment_id,
            run_id=run_id,
            cause=error,
            phase=PromotionPhase.VERIFICATION,
        ) from error

    return _destination_run(
        run,
        attempt_id,
        forced=attempt_kind == "forced",
    )


def ensure_registered_model(
    *,
    bundle: TransferBundle,
    connection: WorkspaceConnection,
    model_name: str,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Return an existing model container or create it without changing a winner."""
    client = connection.mlflow_client
    try:
        return call_with_retry(
            lambda: client.get_registered_model(model_name),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception as read_error:
        if not _is_not_found(read_error):
            raise _destination_error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_FAILED,
                message="destination registered model lookup failed",
                retryable=is_transient_exception(read_error),
                model_name=model_name,
                cause=read_error,
                phase=PromotionPhase.REGISTRATION,
            ) from read_error

    description = _selected_metadata(bundle).registered_model_description
    create_error: Exception | None = None
    try:
        client.create_registered_model(model_name, description=description)
    except Exception as error:
        create_error = error
        if not (_is_already_exists(error) or is_transient_exception(error)):
            raise _destination_error(
                bundle=bundle,
                code=PromotionErrorCode.REGISTRATION_FAILED,
                message="destination registered model creation failed",
                retryable=False,
                model_name=model_name,
                cause=error,
                phase=PromotionPhase.REGISTRATION,
            ) from error

    try:
        return call_with_retry(
            lambda: client.get_registered_model(model_name),
            policy=retry_policy,
            sleep=sleep,
        )
    except Exception as reread_error:
        raise _destination_error(
            bundle=bundle,
            code=PromotionErrorCode.REGISTRATION_FAILED,
            message="destination registered model creation could not be verified",
            retryable=is_transient_exception(reread_error),
            model_name=model_name,
            cause=reread_error,
            phase=PromotionPhase.REGISTRATION,
        ) from reread_error
