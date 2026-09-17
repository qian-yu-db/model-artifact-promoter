"""Selection and verification of MLflow metadata transferred between runs."""

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping

from mlflow.entities import Metric

from model_artifact_promoter.models import MetadataMode, MetadataSelection
from model_artifact_promoter.provenance import PARAM_REGISTRATION_CREATE_OWNER


PROTECTED_TAG_PREFIXES = ("mlflow.", "databricks.", "model_artifact_promoter.")
PROTECTED_PARAMETER_KEYS = frozenset({PARAM_REGISTRATION_CREATE_OWNER})


@dataclass(frozen=True)
class MetricRecord:
    """A serializable, complete representation of one MLflow metric point."""

    key: str
    value: float
    timestamp: int
    step: int

    @classmethod
    def from_mlflow(cls, metric: Metric) -> "MetricRecord":
        return cls(metric.key, metric.value, metric.timestamp, metric.step)


@dataclass(frozen=True)
class SelectedMetadata:
    """The immutable metadata explicitly chosen for transfer."""

    params: Mapping[str, str]
    metrics: Mapping[str, tuple[MetricRecord, ...]]
    run_tags: Mapping[str, str]
    model_version_tags: Mapping[str, str]
    registered_model_description: str | None
    model_version_description: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType({key: tuple(value) for key, value in self.metrics.items()}),
        )
        object.__setattr__(self, "run_tags", MappingProxyType(dict(self.run_tags)))
        object.__setattr__(
            self,
            "model_version_tags",
            MappingProxyType(dict(self.model_version_tags)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": dict(sorted(self.params.items())),
            "metrics": {
                key: [asdict(point) for point in points]
                for key, points in sorted(self.metrics.items())
            },
            "run_tags": dict(sorted(self.run_tags.items())),
            "model_version_tags": dict(sorted(self.model_version_tags.items())),
            "registered_model_description": self.registered_model_description,
            "model_version_description": self.model_version_description,
        }


def _is_protected_tag(key: str) -> bool:
    return key.startswith(PROTECTED_TAG_PREFIXES)


def _allowlisted_values(
    available: Mapping[str, Any], keys: tuple[str, ...], kind: str
) -> dict[str, Any]:
    selected = {}
    for key in keys:
        if key not in available:
            raise KeyError(key)
        selected[key] = available[key]
    return selected


def _user_defined_tags(tags: Mapping[str, str]) -> dict[str, str]:
    return {key: value for key, value in tags.items() if not _is_protected_tag(key)}


def _allowlisted_tags(
    available: Mapping[str, str], keys: tuple[str, ...], kind: str
) -> dict[str, str]:
    selected = _allowlisted_values(available, keys, kind)
    protected = next((key for key in selected if _is_protected_tag(key)), None)
    if protected is not None:
        raise ValueError(f"protected {kind} cannot be selected: {protected}")
    return selected


def _allowlisted_parameters(
    available: Mapping[str, str], keys: tuple[str, ...]
) -> dict[str, str]:
    selected = _allowlisted_values(available, keys, "parameter")
    protected = next(
        (key for key in selected if key in PROTECTED_PARAMETER_KEYS), None
    )
    if protected is not None:
        raise ValueError(f"protected parameter cannot be selected: {protected}")
    return selected


def _metric_history(client: Any, run_id: str, key: str) -> tuple[MetricRecord, ...]:
    points = [MetricRecord.from_mlflow(metric) for metric in client.get_metric_history(run_id, key)]
    return tuple(sorted(points, key=lambda point: (point.timestamp, point.step, point.value)))


def select_metadata(
    client: Any,
    run: Any,
    registered_model: Any,
    model_version: Any,
    selection: MetadataSelection,
) -> SelectedMetadata:
    """Select source metadata according to ``selection`` without dropping histories."""
    run_data = run.data
    params = run_data.params
    metrics = run_data.metrics
    run_tags = run_data.tags
    model_version_tags = getattr(model_version, "tags", {}) or {}

    if selection.mode is MetadataMode.ESSENTIAL:
        selected_params: dict[str, str] = {}
        selected_metric_keys: tuple[str, ...] = ()
        selected_run_tags: dict[str, str] = {}
        selected_model_version_tags: dict[str, str] = {}
    elif selection.mode is MetadataMode.ALLOWLISTED:
        selected_params = _allowlisted_parameters(params, selection.parameter_keys)
        _allowlisted_values(metrics, selection.metric_keys, "metric")
        selected_metric_keys = tuple(selection.metric_keys)
        selected_run_tags = _allowlisted_tags(run_tags, selection.run_tag_keys, "run tag")
        selected_model_version_tags = _allowlisted_tags(
            model_version_tags,
            selection.model_version_tag_keys,
            "model version tag",
        )
    elif selection.mode is MetadataMode.ALL_USER_DEFINED:
        selected_params = {
            key: value
            for key, value in params.items()
            if key not in PROTECTED_PARAMETER_KEYS
        }
        selected_metric_keys = tuple(metrics)
        selected_run_tags = _user_defined_tags(run_tags)
        selected_model_version_tags = _user_defined_tags(model_version_tags)
    else:
        raise ValueError(f"unsupported metadata selection mode: {selection.mode!r}")

    selected_metrics = {
        key: _metric_history(client, run.info.run_id, key)
        for key in sorted(selected_metric_keys)
    }
    return SelectedMetadata(
        params=selected_params,
        metrics=selected_metrics,
        run_tags=selected_run_tags,
        model_version_tags=selected_model_version_tags,
        registered_model_description=getattr(registered_model, "description", None),
        model_version_description=getattr(model_version, "description", None),
    )


def assert_run_metadata_matches(client: Any, run: Any, expected: SelectedMetadata) -> None:
    """Assert that a destination run contains all selected values and histories exactly."""
    actual_params = {key: run.data.params.get(key) for key in expected.params}
    if actual_params != dict(expected.params):
        raise AssertionError(
            f"run parameters do not match selected metadata: {actual_params!r}"
        )

    actual_tags = {key: run.data.tags.get(key) for key in expected.run_tags}
    if actual_tags != dict(expected.run_tags):
        raise AssertionError(f"run tags do not match selected metadata: {actual_tags!r}")

    for key, expected_history in expected.metrics.items():
        actual_history = _metric_history(client, run.info.run_id, key)
        if actual_history != expected_history:
            raise AssertionError(
                f"metric history for {key!r} does not match selected metadata: "
                f"{actual_history!r}"
            )
