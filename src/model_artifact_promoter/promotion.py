"""Synchronous orchestration for one targeted model-version promotion."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys
import tempfile
import uuid

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.destination import (
    DestinationRun,
    ensure_registered_model,
    verify_destination_run,
    write_destination_run,
)
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.manifest import (
    MANIFEST_SCHEMA_VERSION,
    TransferBundle,
    create_bundle,
    load_verified_bundle,
)
from model_artifact_promoter.models import (
    DestinationReference,
    PromotionDisposition,
    PromotionRequest,
    PromotionResult,
    SourceReference,
)
from model_artifact_promoter.preflight import PreflightContext, run_preflight
from model_artifact_promoter.provenance import (
    compute_promotion_id,
    installed_package_version,
)
from model_artifact_promoter.reconcile import (
    ReconciliationAction,
    ReconciliationDecision,
    decide_reconciliation,
    finalize_stale_running_runs,
)
from model_artifact_promoter.registration import (
    RegisteredDestination,
    register_and_verify,
    resume_and_verify,
    verify_existing_ready_version,
)
from model_artifact_promoter.source import (
    ResolvedSource,
    download_source_artifact,
    resolve_source,
)


_LOGGER = logging.getLogger(__name__)


def _log_phase(phase: PromotionPhase, promotion_id: str | None = None) -> None:
    _LOGGER.info(
        "promotion phase=%s promotion_id=%s",
        phase.value,
        promotion_id or "unresolved",
    )


def _resources(
    request: PromotionRequest,
    *,
    preflight: PreflightContext | None,
    resolved: ResolvedSource | None,
    retained_transfer_dir: Path | None,
    destination_run_id: str | None,
    destination_model_version: str | None,
) -> PartialResources:
    return PartialResources(
        source_workspace_id=(
            preflight.source_identity.workspace_id if preflight is not None else None
        ),
        source_model_name=request.source_model_name,
        source_model_version=request.source_model_version,
        source_run_id=(resolved.reference.run_id if resolved is not None else None),
        destination_workspace_id=(
            preflight.destination_identity.workspace_id
            if preflight is not None
            else None
        ),
        destination_experiment_id=(
            preflight.destination_experiment_id if preflight is not None else None
        ),
        destination_run_id=destination_run_id,
        destination_model_name=request.destination_model_name,
        destination_model_version=destination_model_version,
        transfer_dir=retained_transfer_dir,
    )


def _structured_error(
    *,
    code: PromotionErrorCode,
    phase: PromotionPhase,
    message: str,
    resources: PartialResources,
    cause: Exception | None = None,
) -> PromotionError:
    return PromotionError(
        code=code,
        phase=phase,
        message=message,
        retryable=False,
        resources=resources,
        cause=cause,
    )


def _known_or_existing(existing: object | None, known: object | None) -> object | None:
    return existing if existing is not None else known


def _enrich_error_resources(
    error: PromotionError,
    *,
    request: PromotionRequest,
    preflight: PreflightContext | None,
    resolved: ResolvedSource | None,
    retained_transfer_dir: Path | None,
    destination_run_id: str | None,
    destination_model_version: str | None,
) -> None:
    """Add orchestrator-known IDs while preserving component-specific IDs."""
    known = _resources(
        request,
        preflight=preflight,
        resolved=resolved,
        retained_transfer_dir=retained_transfer_dir,
        destination_run_id=destination_run_id,
        destination_model_version=destination_model_version,
    )
    existing = error.resources
    error.resources = PartialResources(
        source_workspace_id=_known_or_existing(
            existing.source_workspace_id, known.source_workspace_id
        ),
        source_model_name=_known_or_existing(
            existing.source_model_name, known.source_model_name
        ),
        source_model_version=_known_or_existing(
            existing.source_model_version, known.source_model_version
        ),
        source_run_id=_known_or_existing(existing.source_run_id, known.source_run_id),
        destination_workspace_id=_known_or_existing(
            existing.destination_workspace_id, known.destination_workspace_id
        ),
        destination_experiment_id=_known_or_existing(
            existing.destination_experiment_id, known.destination_experiment_id
        ),
        destination_run_id=_known_or_existing(
            existing.destination_run_id, known.destination_run_id
        ),
        destination_model_name=_known_or_existing(
            existing.destination_model_name, known.destination_model_name
        ),
        destination_model_version=_known_or_existing(
            existing.destination_model_version, known.destination_model_version
        ),
        # Component bundles are ephemeral unless the caller configured retention.
        transfer_dir=retained_transfer_dir,
    )


def _assert_reconciled_run_identity(
    *,
    run: DestinationRun,
    decision: ReconciliationDecision,
    expected_experiment_id: str,
    destination_model_name: str,
) -> None:
    actual_kind = "forced" if run.forced else "normal"
    if (
        run.experiment_id != expected_experiment_id
        or (decision.attempt_id is not None and run.attempt_id != decision.attempt_id)
        or (
            decision.attempt_kind is not None
            and actual_kind != decision.attempt_kind
        )
    ):
        raise PromotionError(
            code=PromotionErrorCode.DESTINATION_CONFLICT,
            phase=PromotionPhase.VERIFICATION,
            message="destination promotion run identity conflicts with reconciliation",
            retryable=False,
            resources=PartialResources(
                destination_experiment_id=run.experiment_id,
                destination_run_id=run.run_id,
                destination_model_name=destination_model_name,
                destination_model_version=decision.model_version,
            ),
        )


def _decision_has_identity(decision: ReconciliationDecision) -> bool:
    values = (
        decision.manifest_sha256,
        decision.manifest_schema_version,
        decision.manifest_package_version,
        decision.manifest_created_at,
    )
    if all(value is None for value in values):
        return False
    if any(value is None for value in values):
        raise ValueError("reconciliation manifest identity is incomplete")
    return True


def _metadata_value(value: Mapping[str, object]) -> dict[str, object]:
    metrics = {
        str(key): [dict(point) for point in points]
        for key, points in value["metrics"].items()
    }
    return {
        "params": dict(value["params"]),
        "metrics": metrics,
        "run_tags": dict(value["run_tags"]),
        "model_version_tags": dict(value["model_version_tags"]),
        "registered_model_description": value.get("registered_model_description"),
        "model_version_description": value.get("model_version_description"),
    }


def _bundle_matches_request(
    bundle: TransferBundle,
    resolved: ResolvedSource,
    request: PromotionRequest,
    promotion_id: str,
) -> bool:
    source = resolved.reference
    expected_source = {
        "workspace_id": source.workspace_id,
        "host": source.host,
        "model_name": source.model_name,
        "model_version": source.model_version,
        "run_id": source.run_id,
        "artifact_uri": resolved.artifact_uri,
    }
    expected_destination = {
        "model_name": request.destination_model_name,
        "experiment_name": request.destination_experiment_name,
    }
    return (
        bundle.manifest.schema_version == MANIFEST_SCHEMA_VERSION
        and bundle.manifest.promotion_id == promotion_id
        and dict(bundle.manifest.source) == expected_source
        and dict(bundle.manifest.destination) == expected_destination
        and _metadata_value(bundle.manifest.metadata) == resolved.metadata.to_dict()
    )


def _require_decision_value(value: str | None, name: str) -> str:
    if value is None:
        raise ValueError(f"reconciliation decision is missing {name}")
    return value


def _promotion_result(
    *,
    disposition: PromotionDisposition,
    source: SourceReference,
    destination: RegisteredDestination,
    experiment_id: str,
    promotion_id: str,
    bundle: TransferBundle,
    retained_transfer_dir: Path | None,
    decision: ReconciliationDecision,
) -> PromotionResult:
    return PromotionResult(
        disposition=disposition,
        source=source,
        destination=DestinationReference(
            model_name=destination.model_name,
            model_version=destination.model_version,
            run_id=destination.run_id,
            experiment_id=experiment_id,
        ),
        promotion_id=promotion_id,
        manifest_sha256=bundle.manifest_sha256,
        transfer_dir=retained_transfer_dir,
        prior_attempts=decision.prior_attempts,
    )


def promote_model_version(
    request: PromotionRequest,
    source: WorkspaceConnection,
    destination: WorkspaceConnection,
) -> PromotionResult:
    """Promote one exact model version and return its verified destination."""
    phase = PromotionPhase.PREFLIGHT
    preflight: PreflightContext | None = None
    resolved: ResolvedSource | None = None
    promotion_id: str | None = None
    destination_run_id: str | None = None
    destination_model_version: str | None = None
    retained_transfer_dir: Path | None = None
    implicit_directory: tempfile.TemporaryDirectory[str] | None = None

    try:
        _log_phase(phase)
        preflight = run_preflight(request, source, destination)

        phase = PromotionPhase.SOURCE_READ
        _log_phase(phase)
        resolved = resolve_source(request, source, preflight.source_identity)
        promotion_id = compute_promotion_id(
            resolved.reference, request.destination_model_name
        )

        phase = PromotionPhase.DESTINATION_WRITE
        _log_phase(phase, promotion_id)
        decision = decide_reconciliation(
            connection=destination,
            destination_model_name=request.destination_model_name,
            destination_experiment_id=preflight.destination_experiment_id,
            promotion_id=promotion_id,
            force_new_version=request.force_new_version,
        )
        _LOGGER.info(
            (
                "promotion reconciliation promotion_id=%s action=%s "
                "attempt_id=%s run_id=%s model_version=%s"
            ),
            promotion_id,
            decision.action.value,
            decision.attempt_id or "none",
            decision.run_id or "none",
            decision.model_version or "none",
        )
        try:
            has_remote_identity = _decision_has_identity(decision)
        except ValueError as error:
            raise _structured_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                phase=PromotionPhase.VERIFICATION,
                message="destination promotion has incomplete manifest identity",
                resources=_resources(
                    request,
                    preflight=preflight,
                    resolved=resolved,
                    retained_transfer_dir=None,
                    destination_run_id=decision.run_id,
                    destination_model_version=decision.model_version,
                ),
                cause=error,
            ) from error
        if (
            has_remote_identity
            and decision.manifest_schema_version != MANIFEST_SCHEMA_VERSION
        ):
            raise _structured_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                phase=PromotionPhase.VERIFICATION,
                message="destination promotion uses an unsupported manifest schema",
                resources=_resources(
                    request,
                    preflight=preflight,
                    resolved=resolved,
                    retained_transfer_dir=None,
                    destination_run_id=decision.run_id,
                    destination_model_version=decision.model_version,
                ),
            )

        if request.transfer_dir is None:
            implicit_directory = tempfile.TemporaryDirectory(
                prefix="model-artifact-promoter-"
            )
            transfer_base = Path(implicit_directory.name)
        else:
            transfer_base = request.transfer_dir
            transfer_base.mkdir(parents=True, exist_ok=True)
        bundle_root = transfer_base / promotion_id
        retained_transfer_dir = (
            bundle_root if request.transfer_dir is not None else None
        )

        phase = PromotionPhase.BUNDLE_BUILD
        _log_phase(phase, promotion_id)
        try:
            if bundle_root.exists() or bundle_root.is_symlink():
                bundle = load_verified_bundle(bundle_root)
            else:
                with tempfile.TemporaryDirectory(
                    prefix=f".{promotion_id}.source-", dir=transfer_base
                ) as staging:
                    source_dir = download_source_artifact(
                        resolved, source, Path(staging)
                    )
                    bundle = create_bundle(
                        source_dir=source_dir,
                        bundle_root=bundle_root,
                        source=resolved.reference,
                        source_artifact_uri=resolved.artifact_uri,
                        destination_model_name=request.destination_model_name,
                        destination_experiment_name=request.destination_experiment_name,
                        metadata=resolved.metadata,
                        package_version=(
                            decision.manifest_package_version
                            if has_remote_identity
                            else installed_package_version()
                        ),
                        created_at=(
                            decision.manifest_created_at
                            if has_remote_identity
                            else datetime.now(timezone.utc).isoformat()
                        ),
                    )
        except PromotionError:
            raise
        except (OSError, ValueError) as error:
            raise _structured_error(
                code=PromotionErrorCode.INVALID_MODEL_ARTIFACT,
                phase=PromotionPhase.BUNDLE_BUILD,
                message="model transfer bundle is invalid",
                resources=_resources(
                    request,
                    preflight=preflight,
                    resolved=resolved,
                    retained_transfer_dir=retained_transfer_dir,
                    destination_run_id=decision.run_id,
                    destination_model_version=decision.model_version,
                ),
                cause=error,
            ) from error

        if not _bundle_matches_request(bundle, resolved, request, promotion_id):
            code = (
                PromotionErrorCode.DESTINATION_CONFLICT
                if has_remote_identity
                else PromotionErrorCode.INVALID_MODEL_ARTIFACT
            )
            raise _structured_error(
                code=code,
                phase=PromotionPhase.VERIFICATION,
                message="model transfer bundle does not match the promotion request",
                resources=_resources(
                    request,
                    preflight=preflight,
                    resolved=resolved,
                    retained_transfer_dir=retained_transfer_dir,
                    destination_run_id=decision.run_id,
                    destination_model_version=decision.model_version,
                ),
            )
        if (
            has_remote_identity
            and bundle.manifest_sha256 != decision.manifest_sha256
        ):
            raise _structured_error(
                code=PromotionErrorCode.DESTINATION_CONFLICT,
                phase=PromotionPhase.VERIFICATION,
                message="model transfer bundle conflicts with prior promotion attempts",
                resources=_resources(
                    request,
                    preflight=preflight,
                    resolved=resolved,
                    retained_transfer_dir=retained_transfer_dir,
                    destination_run_id=decision.run_id,
                    destination_model_version=decision.model_version,
                ),
            )

        phase = PromotionPhase.VERIFICATION
        _log_phase(phase, promotion_id)
        if decision.action is ReconciliationAction.REUSE_READY:
            destination_run_id = _require_decision_value(decision.run_id, "run ID")
            destination_model_version = _require_decision_value(
                decision.model_version, "model version"
            )
            destination_run = verify_destination_run(
                bundle=bundle,
                connection=destination,
                run_id=destination_run_id,
            )
            _assert_reconciled_run_identity(
                run=destination_run,
                decision=decision,
                expected_experiment_id=preflight.destination_experiment_id,
                destination_model_name=request.destination_model_name,
            )
            registered = verify_existing_ready_version(
                bundle=bundle,
                model_version=destination_model_version,
                expected_run_id=destination_run_id,
                request=request,
                connection=destination,
            )
            disposition = PromotionDisposition.REUSED
        elif decision.action is ReconciliationAction.RESUME_PENDING:
            destination_run_id = _require_decision_value(decision.run_id, "run ID")
            destination_model_version = _require_decision_value(
                decision.model_version, "model version"
            )
            destination_run = verify_destination_run(
                bundle=bundle,
                connection=destination,
                run_id=destination_run_id,
            )
            _assert_reconciled_run_identity(
                run=destination_run,
                decision=decision,
                expected_experiment_id=preflight.destination_experiment_id,
                destination_model_name=request.destination_model_name,
            )
            registered = resume_and_verify(
                bundle=bundle,
                model_version=destination_model_version,
                expected_run_id=destination_run_id,
                request=request,
                connection=destination,
            )
            disposition = PromotionDisposition.REUSED
        else:
            phase = PromotionPhase.DESTINATION_WRITE
            _log_phase(phase, promotion_id)
            if decision.action is ReconciliationAction.RESUME_RUN:
                destination_run_id = _require_decision_value(
                    decision.run_id, "run ID"
                )
                destination_run = verify_destination_run(
                    bundle=bundle,
                    connection=destination,
                    run_id=destination_run_id,
                )
                _assert_reconciled_run_identity(
                    run=destination_run,
                    decision=decision,
                    expected_experiment_id=preflight.destination_experiment_id,
                    destination_model_name=request.destination_model_name,
                )
            elif decision.action is ReconciliationAction.START_NEW:
                finalize_stale_running_runs(destination, decision.stale_run_ids)
                attempt_id = uuid.uuid4().hex
                _LOGGER.info(
                    "promotion attempt promotion_id=%s attempt_id=%s",
                    promotion_id,
                    attempt_id,
                )
                destination_run = write_destination_run(
                    bundle=bundle,
                    connection=destination,
                    experiment_id=preflight.destination_experiment_id,
                    attempt_id=attempt_id,
                    forced=request.force_new_version,
                )
                destination_run_id = destination_run.run_id
            else:
                raise ValueError("reconciliation decision has an unknown action")

            destination_run_id = destination_run.run_id
            phase = PromotionPhase.REGISTRATION
            _log_phase(phase, promotion_id)
            ensure_registered_model(
                bundle=bundle,
                connection=destination,
                model_name=request.destination_model_name,
            )
            registered = register_and_verify(
                bundle=bundle,
                destination_run=destination_run,
                request=request,
                connection=destination,
            )
            destination_model_version = registered.model_version
            disposition = PromotionDisposition.CREATED

        _LOGGER.info(
            "promotion complete promotion_id=%s run_id=%s model_version=%s",
            promotion_id,
            registered.run_id,
            registered.model_version,
        )
        return _promotion_result(
            disposition=disposition,
            source=resolved.reference,
            destination=registered,
            experiment_id=preflight.destination_experiment_id,
            promotion_id=promotion_id,
            bundle=bundle,
            retained_transfer_dir=retained_transfer_dir,
            decision=decision,
        )
    except PromotionError as error:
        _enrich_error_resources(
            error,
            request=request,
            preflight=preflight,
            resolved=resolved,
            retained_transfer_dir=retained_transfer_dir,
            destination_run_id=destination_run_id,
            destination_model_version=destination_model_version,
        )
        _LOGGER.error(
            "promotion failed code=%s phase=%s retryable=%s",
            error.code.value,
            error.phase.value,
            error.retryable,
        )
        raise
    except Exception as error:
        wrapped = _structured_error(
            code=PromotionErrorCode.UNEXPECTED_ERROR,
            phase=phase,
            message="unexpected error during model promotion",
            resources=_resources(
                request,
                preflight=preflight,
                resolved=resolved,
                retained_transfer_dir=retained_transfer_dir,
                destination_run_id=destination_run_id,
                destination_model_version=destination_model_version,
            ),
            cause=error,
        )
        _LOGGER.error(
            "promotion failed code=%s phase=%s retryable=%s",
            wrapped.code.value,
            wrapped.phase.value,
            wrapped.retryable,
        )
        raise wrapped from error
    finally:
        if implicit_directory is not None:
            preserving_error = sys.exc_info()[0] is not None
            try:
                implicit_directory.cleanup()
            except Exception as cleanup_error:
                if preserving_error:
                    _LOGGER.warning(
                        "implicit transfer directory cleanup failed while preserving "
                        "the active promotion error"
                    )
                else:
                    cleanup_failure = _structured_error(
                        code=PromotionErrorCode.UNEXPECTED_ERROR,
                        phase=PromotionPhase.BUNDLE_BUILD,
                        message="implicit transfer directory cleanup failed",
                        resources=_resources(
                            request,
                            preflight=preflight,
                            resolved=resolved,
                            retained_transfer_dir=None,
                            destination_run_id=destination_run_id,
                            destination_model_version=destination_model_version,
                        ),
                        cause=cleanup_error,
                    )
                    _LOGGER.error(
                        "promotion failed code=%s phase=%s retryable=%s",
                        cleanup_failure.code.value,
                        cleanup_failure.phase.value,
                        cleanup_failure.retryable,
                    )
                    raise cleanup_failure from cleanup_error
