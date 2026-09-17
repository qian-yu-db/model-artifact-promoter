from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Literal
from uuid import uuid4

import mlflow
from mlflow.models import infer_signature
import pytest
from sklearn.linear_model import LogisticRegression

from model_artifact_promoter import (
    MetadataSelection,
    PromotionError,
    PromotionRequest,
    PromotionResult,
    WorkspaceConnection,
    promote_model_version,
)


REQUIRED_ENV = (
    "MAP_SOURCE_PROFILE",
    "MAP_DESTINATION_PROFILE",
    "MAP_SOURCE_NAMESPACE",
    "MAP_DESTINATION_NAMESPACE",
    "MAP_DESTINATION_EXPERIMENT_ROOT",
)

SP_REQUIRED_ENV = (
    "MAP_SP_SOURCE_PROFILE",
    "MAP_SP_DESTINATION_PROFILE",
    "MAP_SP_SOURCE_NAMESPACE",
    "MAP_SP_DESTINATION_NAMESPACE",
    "MAP_SP_DESTINATION_EXPERIMENT_ROOT",
)

Side = Literal["source", "destination"]


def require_environment(names):
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        pytest.skip("missing explicit integration variables: " + ", ".join(missing))
    return {name: os.environ[name].strip() for name in names}


@dataclass(frozen=True)
class LiveConfig:
    source_profile: str
    destination_profile: str
    source_namespace: str
    destination_namespace: str
    destination_experiment_root: str
    suffix: str

    @classmethod
    def from_values(
        cls,
        values: dict[str, str],
        *,
        suffix: str,
        prefix: str = "MAP",
    ) -> "LiveConfig":
        return cls(
            source_profile=values[f"{prefix}_SOURCE_PROFILE"],
            destination_profile=values[f"{prefix}_DESTINATION_PROFILE"],
            source_namespace=values[f"{prefix}_SOURCE_NAMESPACE"],
            destination_namespace=values[f"{prefix}_DESTINATION_NAMESPACE"],
            destination_experiment_root=values[
                f"{prefix}_DESTINATION_EXPERIMENT_ROOT"
            ].rstrip("/"),
            suffix=suffix,
        )

    def for_case(self, label: str) -> "LiveConfig":
        safe_label = "".join(
            character if character.isalnum() else "_" for character in label
        ).strip("_")
        return dataclasses.replace(
            self,
            suffix=f"{self.suffix}_{safe_label}_{uuid4().hex[:6]}",
        )

    @property
    def source_model_name(self) -> str:
        return f"{self.source_namespace}.map_source_{self.suffix}"

    @property
    def destination_model_name(self) -> str:
        return f"{self.destination_namespace}.map_destination_{self.suffix}"

    @property
    def source_experiment_name(self) -> str:
        return f"/Shared/map-source-{self.suffix}"

    @property
    def destination_experiment_name(self) -> str:
        return f"{self.destination_experiment_root}/map-destination-{self.suffix}"

    @property
    def destination_catalog(self) -> str:
        return self.destination_namespace.split(".")[0]


@dataclass(frozen=True)
class LiveConnections:
    source: WorkspaceConnection
    destination: WorkspaceConnection


def _live_connections_from_profiles(
    config: LiveConfig,
    *,
    kind: str,
) -> LiveConnections:
    connections = LiveConnections(
        source=WorkspaceConnection.from_profile(config.source_profile),
        destination=WorkspaceConnection.from_profile(config.destination_profile),
    )
    source_workspace_id = connections.source.workspace_client.get_workspace_id()
    destination_workspace_id = (
        connections.destination.workspace_client.get_workspace_id()
    )
    if source_workspace_id == destination_workspace_id:
        pytest.fail(
            f"{kind} source and destination profiles must resolve to "
            "different workspaces"
        )
    return connections


def _validate_namespaces(values: dict[str, str], names: tuple[str, str]) -> None:
    for name in names:
        if len(values[name].split(".")) != 2:
            pytest.fail(f"{name} must be catalog.schema")


@pytest.fixture(scope="session")
def live_config():
    values = require_environment(REQUIRED_ENV)
    _validate_namespaces(
        values, ("MAP_SOURCE_NAMESPACE", "MAP_DESTINATION_NAMESPACE")
    )
    suffix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + uuid4().hex[:8]
    return LiveConfig.from_values(values, suffix=suffix)


@pytest.fixture(scope="session")
def live_connections(live_config):
    return _live_connections_from_profiles(
        live_config,
        kind="user-profile",
    )


@pytest.fixture(scope="session")
def sp_live_config():
    values = require_environment(SP_REQUIRED_ENV)
    _validate_namespaces(
        values, ("MAP_SP_SOURCE_NAMESPACE", "MAP_SP_DESTINATION_NAMESPACE")
    )
    suffix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + uuid4().hex[:8]
    return LiveConfig.from_values(values, suffix=suffix, prefix="MAP_SP")


@pytest.fixture(scope="session")
def sp_live_connections(sp_live_config):
    return _live_connections_from_profiles(
        sp_live_config,
        kind="service-principal",
    )


def _generated_component(name: str) -> str:
    if "/" in name:
        return name.rstrip("/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1]


@dataclass
class OwnedResources:
    suffix: str
    connections: LiveConnections
    model_names: dict[Side, set[str]] = field(
        default_factory=lambda: {"source": set(), "destination": set()}
    )
    experiment_ids: dict[Side, dict[str, str]] = field(
        default_factory=lambda: {"source": {}, "destination": {}}
    )
    run_ids: dict[Side, dict[str, str]] = field(
        default_factory=lambda: {"source": {}, "destination": {}}
    )
    model_versions: dict[Side, set[tuple[str, str]]] = field(
        default_factory=lambda: {"source": set(), "destination": set()}
    )

    def _validate_owner(self, owner_name: str) -> None:
        component = _generated_component(owner_name)
        if self.suffix not in component:
            raise AssertionError(
                f"refusing resource without session suffix in final component: {owner_name}"
            )

    @staticmethod
    def _require_recorded(candidate, recorded, kind: str) -> None:
        if candidate not in recorded:
            raise AssertionError(f"refusing unrecorded {kind}: {candidate!r}")

    def record_model(self, side: Side, model_name: str) -> None:
        self._validate_owner(model_name)
        self.model_names[side].add(model_name)

    def record_experiment(
        self, side: Side, experiment_id: str, experiment_name: str
    ) -> None:
        self._validate_owner(experiment_name)
        self.experiment_ids[side][str(experiment_id)] = experiment_name

    def record_run(self, side: Side, run_id: str, owner_name: str) -> None:
        self._validate_owner(owner_name)
        self.run_ids[side][str(run_id)] = owner_name

    def record_version(
        self, side: Side, model_name: str, model_version: str | int
    ) -> None:
        self._validate_owner(model_name)
        self.model_versions[side].add((model_name, str(model_version)))

    def _identifiers(self) -> list[str]:
        values: list[str] = []
        for side in ("source", "destination"):
            values.extend(
                f"{side} model: {name}" for name in sorted(self.model_names[side])
            )
            values.extend(
                f"{side} experiment: {experiment_id} ({name})"
                for experiment_id, name in sorted(
                    self.experiment_ids[side].items()
                )
            )
            values.extend(
                f"{side} run: {run_id}"
                for run_id in sorted(self.run_ids[side])
            )
            values.extend(
                f"{side} model version: {name}/{version}"
                for name, version in sorted(self.model_versions[side])
            )
        return values

    def cleanup(self) -> None:
        if os.environ.get("MAP_KEEP_TEST_RESOURCES") == "1":
            print("MAP_KEEP_TEST_RESOURCES=1; retained exact owned resources:")
            for identifier in self._identifiers():
                print(identifier)
            return

        failures: list[str] = []

        def delete(kind: str, candidate: str, operation) -> None:
            try:
                operation()
            except Exception as error:
                failures.append(f"{kind} {candidate}: {type(error).__name__}")

        for side in ("source", "destination"):
            client = getattr(self.connections, side).mlflow_client
            versions = self.model_versions[side]
            for candidate in sorted(versions, reverse=True):
                model_name, model_version = candidate
                self._require_recorded(candidate, versions, "model version")
                self._validate_owner(model_name)
                delete(
                    f"{side} model version",
                    f"{model_name}/{model_version}",
                    lambda model_name=model_name, model_version=model_version: (
                        client.delete_model_version(model_name, model_version)
                    ),
                )

            models = self.model_names[side]
            for model_name in sorted(models):
                self._require_recorded(model_name, models, "registered model")
                self._validate_owner(model_name)
                delete(
                    f"{side} registered model",
                    model_name,
                    lambda model_name=model_name: client.delete_registered_model(
                        model_name
                    ),
                )

            runs = self.run_ids[side]
            for run_id, owner_name in sorted(runs.items()):
                self._require_recorded(run_id, runs, "run")
                self._validate_owner(owner_name)
                delete(
                    f"{side} run",
                    run_id,
                    lambda run_id=run_id: client.delete_run(run_id),
                )

            experiments = self.experiment_ids[side]
            for experiment_id, experiment_name in sorted(experiments.items()):
                self._require_recorded(experiment_id, experiments, "experiment")
                self._validate_owner(experiment_name)
                delete(
                    f"{side} experiment",
                    experiment_id,
                    lambda experiment_id=experiment_id: client.delete_experiment(
                        experiment_id
                    ),
                )

        if failures:
            pytest.fail("owned resource cleanup failures: " + "; ".join(failures))


@pytest.fixture(scope="session")
def owned_resources(live_config, live_connections):
    owned = OwnedResources(live_config.suffix, live_connections)
    yield owned
    owned.cleanup()


@pytest.fixture(scope="session")
def sp_owned_resources(sp_live_config, sp_live_connections):
    owned = OwnedResources(sp_live_config.suffix, sp_live_connections)
    yield owned
    owned.cleanup()


def ensure_test_experiment(
    connection: WorkspaceConnection,
    experiment_name: str,
) -> str:
    if connection.mlflow_client.get_experiment_by_name(experiment_name) is not None:
        pytest.fail(f"unique test experiment already exists: {experiment_name}")
    return str(connection.mlflow_client.create_experiment(experiment_name))


def _status_code(error: Exception) -> int | None:
    getter = getattr(error, "get_http_status_code", None)
    if callable(getter):
        value = getter()
        return value if isinstance(value, int) else None
    value = getattr(error, "status_code", None)
    return value if isinstance(value, int) else None


def _assert_destination_targets_absent(
    config: LiveConfig,
    connection: WorkspaceConnection,
) -> None:
    experiment = connection.mlflow_client.get_experiment_by_name(
        config.destination_experiment_name
    )
    if experiment is not None:
        pytest.fail(
            f"unique destination experiment already exists: "
            f"{config.destination_experiment_name}"
        )
    try:
        connection.mlflow_client.get_registered_model(config.destination_model_name)
    except Exception as error:
        if _status_code(error) != 404:
            raise
    else:
        pytest.fail(
            f"unique destination model already exists: {config.destination_model_name}"
        )


def _wait_until_ready(
    connection: WorkspaceConnection,
    model_name: str,
    model_version: str,
    *,
    timeout_seconds: float = 300,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        version = connection.mlflow_client.get_model_version(
            model_name, model_version
        )
        if version.status == "READY":
            return
        if version.status == "FAILED_REGISTRATION":
            pytest.fail(f"source model version registration failed: {model_name}")
        if time.monotonic() >= deadline:
            pytest.fail(f"source model version did not become READY: {model_name}")
        time.sleep(1)


def create_source_model(
    config: LiveConfig,
    connection: WorkspaceConnection,
    tmp_path: Path,
    owned: OwnedResources,
):
    features = [[0.0], [1.0], [2.0], [3.0]]
    labels = [0, 0, 1, 1]
    model = LogisticRegression(random_state=7).fit(features, labels)
    model_dir = tmp_path / "source-model"
    mlflow.sklearn.save_model(
        model,
        model_dir,
        signature=infer_signature(features, model.predict(features)),
        input_example=features[:2],
    )
    experiment_id = ensure_test_experiment(
        connection, config.source_experiment_name
    )
    owned.record_experiment(
        "source", experiment_id, config.source_experiment_name
    )
    run = connection.mlflow_client.create_run(
        experiment_id,
        run_name=f"map-source-{config.suffix}",
        tags={"team": "promotion-test"},
    )
    run_id = str(run.info.run_id)
    owned.record_run("source", run_id, config.source_experiment_name)
    connection.mlflow_client.log_param(run_id, "max_depth", "not-applicable")
    connection.mlflow_client.log_metric(
        run_id,
        "validation_accuracy",
        0.75,
        timestamp=1000,
        step=0,
    )
    connection.mlflow_client.log_metric(
        run_id,
        "validation_accuracy",
        1.0,
        timestamp=2000,
        step=1,
    )
    connection.mlflow_client.log_artifacts(
        run_id, str(model_dir), artifact_path="model"
    )
    connection.mlflow_client.set_terminated(run_id, status="FINISHED")
    connection.mlflow_client.create_registered_model(
        config.source_model_name,
        description="Integration model",
    )
    owned.record_model("source", config.source_model_name)
    version = connection.mlflow_client.create_model_version(
        name=config.source_model_name,
        source=f"runs:/{run_id}/model",
        run_id=run_id,
        tags={"change_ticket": "TEST-1"},
        description="Integration candidate",
    )
    model_version = str(version.version)
    owned.record_version("source", config.source_model_name, model_version)
    _wait_until_ready(connection, config.source_model_name, model_version)
    return model, run_id, model_version


@dataclass
class LiveFixture:
    config: LiveConfig
    source: WorkspaceConnection
    destination: WorkspaceConnection
    owned: OwnedResources
    model: LogisticRegression
    source_run_id: str
    source_model_version: str
    request: PromotionRequest

    @property
    def source_client(self):
        return self.source.mlflow_client

    @property
    def destination_client(self):
        return self.destination.mlflow_client

    @property
    def destination_model_name(self) -> str:
        return self.request.destination_model_name

    @property
    def destination_catalog(self) -> str:
        return self.config.destination_catalog

    @property
    def suffix(self) -> str:
        return self.config.suffix

    def record_destination_model(self) -> None:
        self.owned.record_model("destination", self.destination_model_name)

    def _record_result(self, result: PromotionResult) -> None:
        self.owned.record_model("destination", result.destination.model_name)
        self.owned.record_experiment(
            "destination",
            result.destination.experiment_id,
            self.request.destination_experiment_name,
        )
        self.owned.record_run(
            "destination",
            result.destination.run_id,
            result.destination.model_name,
        )
        self.owned.record_version(
            "destination",
            result.destination.model_name,
            result.destination.model_version,
        )

    def _reconcile_exact_destination_ownership(
        self, request: PromotionRequest
    ) -> None:
        client = self.destination_client
        try:
            experiment = client.get_experiment_by_name(
                request.destination_experiment_name
            )
        except Exception:
            experiment = None
        if experiment is not None:
            experiment_id = str(experiment.experiment_id)
            self.owned.record_experiment(
                "destination",
                experiment_id,
                request.destination_experiment_name,
            )
            try:
                runs = list(client.search_runs(experiment_ids=[experiment_id]))
            except Exception:
                runs = []
            for run in runs:
                self.owned.record_run(
                    "destination",
                    str(run.info.run_id),
                    request.destination_experiment_name,
                )

        try:
            registered_model = client.get_registered_model(
                request.destination_model_name
            )
        except Exception:
            registered_model = None
        if registered_model is None:
            return

        self.owned.record_model("destination", request.destination_model_name)
        escaped_name = request.destination_model_name.replace("\\", "\\\\").replace(
            "'", "\\'"
        )
        page_token: str | None = None
        while True:
            try:
                versions = client.search_model_versions(
                    filter_string=f"name = '{escaped_name}'",
                    max_results=100,
                    page_token=page_token,
                )
            except Exception:
                return
            for version in versions:
                model_version = str(version.version)
                self.owned.record_version(
                    "destination",
                    request.destination_model_name,
                    model_version,
                )
                run_id = getattr(version, "run_id", None)
                if run_id:
                    self.owned.record_run(
                        "destination",
                        str(run_id),
                        request.destination_model_name,
                    )
            token = getattr(versions, "token", None)
            page_token = token if isinstance(token, str) and token else None
            if page_token is None:
                return

    def _record_partial(self, error: PromotionError, request: PromotionRequest) -> None:
        resources = error.resources
        if resources.destination_experiment_id is not None:
            self.owned.record_experiment(
                "destination",
                resources.destination_experiment_id,
                request.destination_experiment_name,
            )
        if resources.destination_run_id is not None:
            self.owned.record_run(
                "destination",
                resources.destination_run_id,
                request.destination_model_name,
            )
        if resources.destination_model_version is not None:
            self.owned.record_model("destination", request.destination_model_name)
            self.owned.record_version(
                "destination",
                request.destination_model_name,
                resources.destination_model_version,
            )
        self._reconcile_exact_destination_ownership(request)

    def promote(
        self,
        *,
        request: PromotionRequest | None = None,
        metadata: MetadataSelection | None = None,
        force_new_version: bool | None = None,
    ) -> PromotionResult:
        selected = request or self.request
        if metadata is not None:
            selected = dataclasses.replace(selected, metadata=metadata)
        if force_new_version is not None:
            selected = dataclasses.replace(
                selected, force_new_version=force_new_version
            )
        try:
            result = promote_model_version(
                selected,
                source=self.source,
                destination=self.destination,
            )
        except PromotionError as error:
            self._record_partial(error, selected)
            raise
        self._record_result(result)
        return result


def _make_live_fixture(
    config: LiveConfig,
    connections: LiveConnections,
    owned: OwnedResources,
    tmp_path: Path,
) -> LiveFixture:
    _assert_destination_targets_absent(config, connections.destination)
    model, run_id, version = create_source_model(
        config, connections.source, tmp_path, owned
    )
    request = PromotionRequest(
        source_model_name=config.source_model_name,
        source_model_version=version,
        destination_model_name=config.destination_model_name,
        destination_experiment_name=config.destination_experiment_name,
        expected_source_run_id=run_id,
        metadata=MetadataSelection.allowlisted(
            parameter_keys=("max_depth",),
            metric_keys=("validation_accuracy",),
            run_tag_keys=("team",),
            model_version_tag_keys=("change_ticket",),
        ),
    )
    return LiveFixture(
        config=config,
        source=connections.source,
        destination=connections.destination,
        owned=owned,
        model=model,
        source_run_id=run_id,
        source_model_version=version,
        request=request,
    )


@pytest.fixture
def live_fixture(
    request,
    live_config,
    live_connections,
    owned_resources,
    tmp_path,
):
    return _make_live_fixture(
        live_config.for_case(request.node.name),
        live_connections,
        owned_resources,
        tmp_path,
    )


@pytest.fixture
def sp_live_fixture(
    request,
    sp_live_config,
    sp_live_connections,
    sp_owned_resources,
    tmp_path,
):
    return _make_live_fixture(
        sp_live_config.for_case(request.node.name),
        sp_live_connections,
        sp_owned_resources,
        tmp_path,
    )
