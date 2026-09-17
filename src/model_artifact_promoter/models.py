from dataclasses import dataclass, field
from enum import Enum
import math
from numbers import Real
from pathlib import Path

from model_artifact_promoter.filters import mlflow_filter_literal


class MetadataMode(str, Enum):
    ESSENTIAL = "essential"
    ALLOWLISTED = "allowlisted"
    ALL_USER_DEFINED = "all_user_defined"


@dataclass(frozen=True)
class MetadataSelection:
    mode: MetadataMode
    parameter_keys: tuple[str, ...] = ()
    metric_keys: tuple[str, ...] = ()
    run_tag_keys: tuple[str, ...] = ()
    model_version_tag_keys: tuple[str, ...] = ()

    @classmethod
    def essential(cls) -> "MetadataSelection":
        return cls(mode=MetadataMode.ESSENTIAL)

    @classmethod
    def allowlisted(
        cls,
        *,
        parameter_keys: tuple[str, ...] = (),
        metric_keys: tuple[str, ...] = (),
        run_tag_keys: tuple[str, ...] = (),
        model_version_tag_keys: tuple[str, ...] = (),
    ) -> "MetadataSelection":
        groups = (parameter_keys, metric_keys, run_tag_keys, model_version_tag_keys)
        if any(not key.strip() for group in groups for key in group):
            raise ValueError("metadata allowlist keys must be non-empty")
        return cls(
            mode=MetadataMode.ALLOWLISTED,
            parameter_keys=tuple(parameter_keys),
            metric_keys=tuple(metric_keys),
            run_tag_keys=tuple(run_tag_keys),
            model_version_tag_keys=tuple(model_version_tag_keys),
        )

    @classmethod
    def all_user_defined(cls) -> "MetadataSelection":
        return cls(mode=MetadataMode.ALL_USER_DEFINED)


def _uc_name(value: str, field_name: str) -> str:
    parts = value.split(".")
    if len(parts) != 3 or any(not part.strip() for part in parts):
        raise ValueError(f"{field_name} must be catalog.schema.model")
    mlflow_filter_literal(value)
    return value


@dataclass(frozen=True)
class PromotionRequest:
    source_model_name: str
    source_model_version: str | int
    destination_model_name: str
    destination_experiment_name: str
    expected_source_run_id: str | None = None
    metadata: MetadataSelection = field(default_factory=MetadataSelection.essential)
    transfer_dir: Path | None = None
    registration_timeout_seconds: float = 600
    force_new_version: bool = False

    def __post_init__(self) -> None:
        version = str(self.source_model_version).strip()
        if not version.isdigit() or int(version) < 1:
            raise ValueError("source_model_version must be a positive integer")
        experiment = self.destination_experiment_name.strip()
        if experiment.startswith("/Workspace/"):
            experiment = experiment[len("/Workspace"):]
        if not experiment.startswith("/") or experiment == "/":
            raise ValueError("destination_experiment_name must be absolute")
        if self.expected_source_run_id is not None and not self.expected_source_run_id.strip():
            raise ValueError("expected_source_run_id must be non-empty when supplied")
        timeout = self.registration_timeout_seconds
        valid_timeout = not isinstance(timeout, bool) and isinstance(timeout, Real)
        if valid_timeout:
            try:
                valid_timeout = math.isfinite(timeout) and timeout > 0
            except (OverflowError, TypeError, ValueError):
                valid_timeout = False
        if not valid_timeout:
            raise ValueError(
                "registration_timeout_seconds must be a finite positive real number"
            )
        object.__setattr__(self, "source_model_version", version)
        object.__setattr__(self, "source_model_name", _uc_name(self.source_model_name, "source_model_name"))
        object.__setattr__(self, "destination_model_name", _uc_name(self.destination_model_name, "destination_model_name"))
        object.__setattr__(self, "destination_experiment_name", experiment)
        if self.transfer_dir is not None:
            object.__setattr__(self, "transfer_dir", Path(self.transfer_dir))


class PromotionDisposition(str, Enum):
    CREATED = "CREATED"
    REUSED = "REUSED"


@dataclass(frozen=True)
class SourceReference:
    workspace_id: int
    host: str
    model_name: str
    model_version: str
    run_id: str


@dataclass(frozen=True)
class DestinationReference:
    model_name: str
    model_version: str
    run_id: str
    experiment_id: str


@dataclass(frozen=True)
class PriorAttempt:
    attempt_id: str | None
    run_id: str | None
    model_version: str | None
    status: str


@dataclass(frozen=True)
class PromotionResult:
    disposition: PromotionDisposition
    source: SourceReference
    destination: DestinationReference
    promotion_id: str
    manifest_sha256: str
    transfer_dir: Path | None
    prior_attempts: tuple[PriorAttempt, ...] = ()
