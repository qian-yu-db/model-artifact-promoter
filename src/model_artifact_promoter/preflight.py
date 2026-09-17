from dataclasses import dataclass
import time
from typing import Callable, TypeVar

from databricks.sdk.errors import (
    AlreadyExists,
    NotFound,
    PermissionDenied,
    ResourceAlreadyExists,
    Unauthenticated,
)

from .connections import WorkspaceConnection, normalize_host
from .errors import PartialResources, PromotionError, PromotionErrorCode, PromotionPhase
from .models import PromotionRequest
from .filters import mlflow_filter_literal
from .retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    call_with_retry,
    is_transient_exception,
)


@dataclass(frozen=True)
class WorkspaceIdentity:
    workspace_id: int
    host: str


@dataclass(frozen=True)
class PreflightContext:
    source_identity: WorkspaceIdentity
    destination_identity: WorkspaceIdentity
    destination_catalog: str
    destination_schema: str
    destination_experiment_id: str


_Result = TypeVar("_Result")


def _status_code(error: Exception) -> int | None:
    if isinstance(error, Unauthenticated):
        return 401
    if isinstance(error, PermissionDenied):
        return 403
    if isinstance(error, NotFound):
        return 404
    if isinstance(error, (AlreadyExists, ResourceAlreadyExists)):
        return 409
    get_status = getattr(error, "get_http_status_code", None)
    if callable(get_status):
        status = get_status()
    else:
        status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _resources(
    request: PromotionRequest,
    source_identity: WorkspaceIdentity | None,
    destination_identity: WorkspaceIdentity | None,
) -> PartialResources:
    return PartialResources(
        source_workspace_id=source_identity.workspace_id if source_identity else None,
        source_model_name=request.source_model_name,
        source_model_version=request.source_model_version,
        destination_workspace_id=(
            destination_identity.workspace_id if destination_identity else None
        ),
        destination_model_name=request.destination_model_name,
    )


def _promotion_error(
    code: PromotionErrorCode,
    message: str,
    request: PromotionRequest,
    source_identity: WorkspaceIdentity | None,
    destination_identity: WorkspaceIdentity | None,
    cause: Exception,
    *,
    retryable: bool = False,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=PromotionPhase.PREFLIGHT,
        message=message,
        retryable=retryable,
        resources=_resources(request, source_identity, destination_identity),
        cause=cause,
    )


def _call(
    operation: Callable[[], _Result],
    *,
    request: PromotionRequest,
    source_identity: WorkspaceIdentity | None,
    destination_identity: WorkspaceIdentity | None,
    missing_code: PromotionErrorCode | None = None,
    action: str,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
    safe_to_retry: bool = True,
    preserve_transient: bool = False,
) -> _Result:
    try:
        if safe_to_retry:
            return call_with_retry(
                operation,
                policy=retry_policy,
                sleep=sleep,
            )
        return operation()
    except PromotionError:
        raise
    except Exception as error:
        status = _status_code(error)
        if status == 401:
            raise _promotion_error(
                PromotionErrorCode.AUTHENTICATION_FAILED,
                f"authentication failed while {action}",
                request,
                source_identity,
                destination_identity,
                error,
            ) from error
        if status == 403:
            raise _promotion_error(
                PromotionErrorCode.PERMISSION_DENIED,
                f"permission denied while {action}",
                request,
                source_identity,
                destination_identity,
                error,
            ) from error
        if status == 404 and missing_code is not None:
            raise _promotion_error(
                missing_code,
                f"required resource was not found while {action}",
                request,
                source_identity,
                destination_identity,
                error,
            ) from error
        if status in {404, 409}:
            raise
        if preserve_transient and is_transient_exception(error):
            raise
        raise _promotion_error(
            PromotionErrorCode.UNEXPECTED_ERROR,
            f"unexpected failure while {action}",
            request,
            source_identity,
            destination_identity,
            error,
            retryable=is_transient_exception(error),
        ) from error


def _probe_identity(
    connection: WorkspaceConnection,
    *,
    request: PromotionRequest,
    source_identity: WorkspaceIdentity | None,
    destination_identity: WorkspaceIdentity | None,
    label: str,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> WorkspaceIdentity:
    _call(
        connection.workspace_client.current_user.me,
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        action=f"probing the {label} workspace identity",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    workspace_id = _call(
        connection.workspace_client.get_workspace_id,
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        action=f"reading the {label} workspace ID",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    _call(
        lambda: connection.mlflow_client.search_experiments(max_results=1),
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        action=f"probing the {label} MLflow tracking service",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    host = normalize_host(connection.workspace_client.config.host)
    return WorkspaceIdentity(workspace_id=workspace_id, host=host)


def _destination_experiment_id(
    request: PromotionRequest,
    destination: WorkspaceConnection,
    source_identity: WorkspaceIdentity,
    destination_identity: WorkspaceIdentity,
    retry_policy: RetryPolicy,
    sleep: Callable[[float], None],
) -> str:
    existing = _call(
        lambda: destination.mlflow_client.get_experiment_by_name(
            request.destination_experiment_name
        ),
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        action="looking up the destination experiment",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    if existing is not None:
        return existing.experiment_id

    parent = request.destination_experiment_name.rsplit("/", 1)[0]
    if parent:
        _call(
            lambda: destination.workspace_client.workspace.mkdirs(parent),
            request=request,
            source_identity=source_identity,
            destination_identity=destination_identity,
            action="creating the destination experiment parent directory",
            retry_policy=retry_policy,
            sleep=sleep,
            safe_to_retry=False,
        )
    try:
        return _call(
            lambda: destination.mlflow_client.create_experiment(
                request.destination_experiment_name
            ),
            request=request,
            source_identity=source_identity,
            destination_identity=destination_identity,
            action="creating the destination experiment",
            retry_policy=retry_policy,
            sleep=sleep,
            safe_to_retry=False,
            preserve_transient=True,
        )
    except Exception as error:
        ambiguous_create = _status_code(error) == 409 or is_transient_exception(error)
        if not ambiguous_create:
            raise
        winner = _call(
            lambda: destination.mlflow_client.get_experiment_by_name(
                request.destination_experiment_name
            ),
            request=request,
            source_identity=source_identity,
            destination_identity=destination_identity,
            action="re-reading the destination experiment after a create race",
            retry_policy=retry_policy,
            sleep=sleep,
        )
        if winner is not None:
            return winner.experiment_id
        if is_transient_exception(error):
            raise _promotion_error(
                PromotionErrorCode.UNEXPECTED_ERROR,
                "destination experiment creation was ambiguous and no winner is visible",
                request,
                source_identity,
                destination_identity,
                error,
                retryable=True,
            ) from error
        raise


def run_preflight(
    request: PromotionRequest,
    source: WorkspaceConnection,
    destination: WorkspaceConnection,
    *,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
) -> PreflightContext:
    """Verify both explicitly supplied workspaces before any destination writes."""
    source_identity = _probe_identity(
        source,
        request=request,
        source_identity=None,
        destination_identity=None,
        label="source",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    destination_identity = _probe_identity(
        destination,
        request=request,
        source_identity=source_identity,
        destination_identity=None,
        label="destination",
        retry_policy=retry_policy,
        sleep=sleep,
    )

    _call(
        lambda: source.mlflow_client.get_registered_model(request.source_model_name),
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        missing_code=PromotionErrorCode.SOURCE_NOT_FOUND,
        action="reading the source registered model",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    try:
        _call(
            lambda: destination.mlflow_client.search_model_versions(
                f"name = {mlflow_filter_literal(request.destination_model_name)}"
            ),
            request=request,
            source_identity=source_identity,
            destination_identity=destination_identity,
            action="probing the destination registered model",
            retry_policy=retry_policy,
            sleep=sleep,
        )
    except Exception as error:
        if _status_code(error) != 404:
            raise

    destination_catalog, destination_schema, _ = request.destination_model_name.split(".")
    _call(
        lambda: destination.workspace_client.catalogs.get(destination_catalog),
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        missing_code=PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND,
        action="reading the destination catalog",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    _call(
        lambda: destination.workspace_client.schemas.get(
            f"{destination_catalog}.{destination_schema}"
        ),
        request=request,
        source_identity=source_identity,
        destination_identity=destination_identity,
        missing_code=PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND,
        action="reading the destination schema",
        retry_policy=retry_policy,
        sleep=sleep,
    )
    return PreflightContext(
        source_identity=source_identity,
        destination_identity=destination_identity,
        destination_catalog=destination_catalog,
        destination_schema=destination_schema,
        destination_experiment_id=_destination_experiment_id(
            request,
            destination,
            source_identity,
            destination_identity,
            retry_policy,
            sleep,
        ),
    )
