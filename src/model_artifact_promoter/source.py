"""Exact source-model resolution and artifact download."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

from mlflow.artifacts import download_artifacts

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.metadata import SelectedMetadata, select_metadata
from model_artifact_promoter.models import PromotionRequest, SourceReference
from model_artifact_promoter.preflight import WorkspaceIdentity
from model_artifact_promoter.retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    call_with_retry,
    is_transient_exception,
)


@dataclass(frozen=True)
class ResolvedSource:
    reference: SourceReference
    artifact_uri: str
    metadata: SelectedMetadata


def _status_code(error: Exception) -> int | None:
    get_status = getattr(error, "get_http_status_code", None)
    if callable(get_status):
        status = get_status()
        if isinstance(status, int):
            return status
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _resources(
    request: PromotionRequest,
    identity: WorkspaceIdentity,
    run_id: str | None = None,
) -> PartialResources:
    return PartialResources(
        source_workspace_id=identity.workspace_id,
        source_model_name=request.source_model_name,
        source_model_version=request.source_model_version,
        source_run_id=run_id,
    )


def _source_error(
    *,
    code: PromotionErrorCode,
    message: str,
    request: PromotionRequest,
    identity: WorkspaceIdentity,
    cause: Exception | None = None,
    run_id: str | None = None,
    retryable: bool = False,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=PromotionPhase.SOURCE_READ,
        message=message,
        retryable=retryable,
        resources=_resources(request, identity, run_id),
        cause=cause,
    )


def _classify_source_error(
    error: Exception, request: PromotionRequest, identity: WorkspaceIdentity
) -> PromotionError:
    status = _status_code(error)
    if status == 401:
        code = PromotionErrorCode.AUTHENTICATION_FAILED
        message = "authentication failed while reading the source model"
    elif status == 403:
        code = PromotionErrorCode.PERMISSION_DENIED
        message = "permission denied while reading the source model"
    elif status == 404:
        code = PromotionErrorCode.SOURCE_NOT_FOUND
        message = "source model resource was not found"
    else:
        code = PromotionErrorCode.UNEXPECTED_ERROR
        message = "unexpected error while reading the source model"
    return _source_error(
        code=code,
        message=message,
        request=request,
        identity=identity,
        cause=error,
        retryable=is_transient_exception(error),
    )


def resolve_source(
    request: PromotionRequest,
    connection: WorkspaceConnection,
    identity: WorkspaceIdentity,
    *,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> ResolvedSource:
    """Resolve one exact source model version and its immutable metadata."""
    client = connection.mlflow_client
    try:
        def read_source() -> tuple[Any, str, SelectedMetadata, str]:
            model_version = client.get_model_version(
                request.source_model_name, request.source_model_version
            )
            run_id = getattr(model_version, "run_id", None)
            if not run_id:
                raise _source_error(
                    code=PromotionErrorCode.SOURCE_NOT_FOUND,
                    message="source model version has no producing run",
                    request=request,
                    identity=identity,
                )
            if (
                request.expected_source_run_id is not None
                and run_id != request.expected_source_run_id
            ):
                raise _source_error(
                    code=PromotionErrorCode.SOURCE_RUN_MISMATCH,
                    message=(
                        "source model version run ID does not match the expected "
                        "run ID"
                    ),
                    request=request,
                    identity=identity,
                    run_id=run_id,
                )
            registered_model = client.get_registered_model(request.source_model_name)
            run = client.get_run(run_id)
            metadata = select_metadata(
                client, run, registered_model, model_version, request.metadata
            )
            artifact_uri = client.get_model_version_download_uri(
                request.source_model_name, request.source_model_version
            )
            return model_version, str(run_id), metadata, str(artifact_uri)

        _, run_id, metadata, artifact_uri = call_with_retry(
            read_source,
            policy=retry_policy,
            sleep=sleep,
        )
    except PromotionError:
        raise
    except Exception as error:
        raise _classify_source_error(error, request, identity) from error

    reference = SourceReference(
        workspace_id=identity.workspace_id,
        host=identity.host,
        model_name=request.source_model_name,
        model_version=request.source_model_version,
        run_id=run_id,
    )
    return ResolvedSource(
        reference=reference,
        artifact_uri=artifact_uri,
        metadata=metadata,
    )


def download_source_artifact(
    resolved: ResolvedSource,
    connection: WorkspaceConnection,
    destination_dir: Path,
    *,
    downloader: Callable[..., str] = download_artifacts,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download the exact source artifact, retrying only the public download call."""
    try:
        downloaded = call_with_retry(
            lambda: downloader(
                artifact_uri=resolved.artifact_uri,
                dst_path=str(destination_dir),
                tracking_uri=connection.mlflow_client.tracking_uri,
            ),
            policy=retry_policy,
            sleep=sleep,
        )
        path = Path(downloaded)
        if not path.is_dir():
            raise FileNotFoundError(f"downloaded artifact directory does not exist: {path}")
        return path
    except Exception as error:
        raise PromotionError(
            code=PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED,
            phase=PromotionPhase.SOURCE_READ,
            message="source model artifact download failed",
            retryable=is_transient_exception(error),
            resources=PartialResources(
                source_workspace_id=resolved.reference.workspace_id,
                source_model_name=resolved.reference.model_name,
                source_model_version=resolved.reference.model_version,
                source_run_id=resolved.reference.run_id,
                transfer_dir=Path(destination_dir),
            ),
            cause=error,
        ) from error
