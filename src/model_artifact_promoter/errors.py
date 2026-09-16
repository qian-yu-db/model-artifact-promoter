from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class PromotionPhase(str, Enum):
    PREFLIGHT = "preflight"
    SOURCE_READ = "source_read"
    BUNDLE_BUILD = "bundle_build"
    DESTINATION_WRITE = "destination_write"
    REGISTRATION = "registration"
    VERIFICATION = "verification"


class PromotionErrorCode(str, Enum):
    INVALID_INPUT = "invalid_input"
    AUTHENTICATION_FAILED = "authentication_failed"
    PERMISSION_DENIED = "permission_denied"
    SOURCE_NOT_FOUND = "source_not_found"
    DESTINATION_NAMESPACE_NOT_FOUND = "destination_namespace_not_found"
    SOURCE_RUN_MISMATCH = "source_run_mismatch"
    ARTIFACT_DOWNLOAD_FAILED = "artifact_download_failed"
    ARTIFACT_UPLOAD_FAILED = "artifact_upload_failed"
    INVALID_MODEL_ARTIFACT = "invalid_model_artifact"
    MANIFEST_MISMATCH = "manifest_mismatch"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    METADATA_COPY_FAILED = "metadata_copy_failed"
    DESTINATION_WRITE_FAILED = "destination_write_failed"
    DESTINATION_CONFLICT = "destination_conflict"
    REGISTRATION_FAILED = "registration_failed"
    REGISTRATION_TIMEOUT = "registration_timeout"
    UNEXPECTED_ERROR = "unexpected_error"


@dataclass(frozen=True)
class PartialResources:
    source_workspace_id: int | None = None
    source_model_name: str | None = None
    source_model_version: str | None = None
    source_run_id: str | None = None
    destination_workspace_id: int | None = None
    destination_experiment_id: str | None = None
    destination_run_id: str | None = None
    destination_model_name: str | None = None
    destination_model_version: str | None = None
    transfer_dir: Path | None = None


class PromotionError(RuntimeError):
    def __init__(
        self,
        *,
        code: PromotionErrorCode,
        phase: PromotionPhase,
        message: str,
        retryable: bool,
        resources: PartialResources | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.retryable = retryable
        self.resources = resources or PartialResources()
        self.cause = cause

    def to_dict(self) -> dict[str, Any]:
        resources = asdict(self.resources)
        if resources["transfer_dir"] is not None:
            resources["transfer_dir"] = str(resources["transfer_dir"])
        return {
            "code": self.code.value,
            "phase": self.phase.value,
            "message": str(self),
            "retryable": self.retryable,
            "resources": resources,
        }
