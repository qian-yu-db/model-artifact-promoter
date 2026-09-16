# Model Artifact Promoter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a customer-owned Python package that safely promotes exactly one simple MLflow Unity Catalog model version between explicitly authenticated Databricks workspaces.

**Architecture:** A synchronous orchestrator composes isolated preflight, source-reading, bundle, destination-writing, reconciliation, and registration components. Public `MlflowClient` and `WorkspaceClient` APIs perform all remote work; a versioned local manifest and SHA-256 file inventory make every transfer verifiable and retry-safe.

**Tech Stack:** Python 3.10-3.12, MLflow 3, Databricks SDK for Python, PyYAML, pytest, Hatchling, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-09-15-model-artifact-promoter-design.md`

## Global Constraints

- Support Python 3.10 through 3.12.
- Declare `mlflow>=3.1,<4` and `databricks-sdk>=0.60,<1` as runtime dependencies.
- Support Unity Catalog only; model names must be `catalog.schema.model`.
- Support simple models only; do not recreate Feature Store or Feature Engineering lineage.
- Promote one source model name and version and copy only its model artifact, not the complete source run.
- Use only public MLflow and Databricks SDK APIs; do not import `mlflow_export_import`, use private MLflow internals, or send raw registration REST calls.
- Require explicit source and destination profiles or injected client pairs; never silently select `DEFAULT`.
- Support user OAuth, PAT, and OAuth machine-to-machine service-principal profiles through Databricks unified authentication.
- Validate destination catalog and schema but never create them.
- Create the destination experiment and registered model when missing; preserve existing registered-model metadata.
- Be idempotent by default and never blindly retry run or model-version creation.
- Reuse one stable manifest identity for every retry or forced attempt of the same promotion ID; wall-clock bundle creation must not break idempotency.
- Never automatically delete remote resources after an operational failure.
- Never silently omit artifacts or caller-selected metadata.
- Do not add a CLI or asynchronous API in the initial release.

## File Map

- `pyproject.toml`: package metadata, dependency bounds, build backend, pytest configuration, and test extras.
- `.gitignore`: virtual environments, Python caches, build products, coverage files, and local bundles.
- `src/model_artifact_promoter/__init__.py`: intentionally small public exports.
- `src/model_artifact_promoter/models.py`: immutable request, selection, reference, attempt, and result types.
- `src/model_artifact_promoter/errors.py`: phases, stable error codes, partial resources, and `PromotionError`.
- `src/model_artifact_promoter/connections.py`: explicit profile and injected-client construction.
- `src/model_artifact_promoter/preflight.py`: workspace identity, destination namespace, and experiment setup.
- `src/model_artifact_promoter/retry.py`: transient-error classification and bounded backoff.
- `src/model_artifact_promoter/metadata.py`: metadata selection, filtering, serialization, and comparison.
- `src/model_artifact_promoter/provenance.py`: reserved tags and deterministic promotion IDs.
- `src/model_artifact_promoter/manifest.py`: artifact validation, canonical manifests, digests, and bundles.
- `src/model_artifact_promoter/source.py`: exact source version/run resolution and artifact download.
- `src/model_artifact_promoter/destination.py`: destination run transfer, verification, and model-container creation.
- `src/model_artifact_promoter/registration.py`: registration, polling, metadata repair, and artifact verification.
- `src/model_artifact_promoter/reconcile.py`: prior-attempt discovery and deterministic decisions.
- `src/model_artifact_promoter/promotion.py`: top-level orchestration and local-directory lifecycle.
- `tests/unit/fakes.py`: shared public-surface remote exceptions and deterministic test helpers.
- `tests/unit/`: network-free focused coverage.
- `tests/integration/`: opt-in two-workspace Databricks coverage.
- `README.md`: installation, authentication, usage, limitations, and operational behavior.
- `.github/workflows/ci.yml`: unit matrix and wheel smoke test.
- `.github/workflows/databricks-smoke.yml`: explicitly configured live smoke tests.
- `.github/dependabot.yml`: monthly Python and GitHub Actions update proposals.

---

### Task 1: Package Scaffold, Public Contracts, and Structured Errors

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `src/model_artifact_promoter/__init__.py`
- Create: `src/model_artifact_promoter/models.py`
- Create: `src/model_artifact_promoter/errors.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/unit/fakes.py`
- Create: `tests/unit/test_models.py`
- Create: `tests/unit/test_errors.py`

**Interfaces:**
- Consumes: None.
- Produces: `MetadataSelection`, `PromotionRequest`, `PromotionDisposition`, `SourceReference`, `DestinationReference`, `PriorAttempt`, `PromotionResult`, `PromotionPhase`, `PromotionErrorCode`, `PartialResources`, and `PromotionError`.

- [ ] **Step 1: Add package metadata, ignore rules, and failing public-contract tests**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling>=1.25,<2"]
build-backend = "hatchling.build"

[project]
name = "model-artifact-promoter"
version = "0.1.0"
description = "Promote one MLflow Unity Catalog model version between Databricks workspaces"
readme = "README.md"
requires-python = ">=3.10,<3.13"
dependencies = [
  "databricks-sdk>=0.60,<1",
  "mlflow>=3.1,<4",
  "PyYAML>=6,<7",
  "requests>=2.31,<3",
]

[project.optional-dependencies]
test = [
  "build>=1.2,<2",
  "pytest>=8,<9",
  "pytest-cov>=5,<8",
  "scikit-learn>=1.5,<2",
]

[tool.hatch.build.targets.wheel]
packages = ["src/model_artifact_promoter"]

[tool.pytest.ini_options]
testpaths = ["tests/unit"]
markers = [
  "databricks: requires explicit source and destination Databricks profiles",
  "service_principal: requires explicit OAuth M2M profiles",
]
```

Create an empty package `__init__.py`. Create `README.md` with the package name, the one-model UC promotion goal, and a link to the design spec. Use this exact `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.coverage
htmlcov/
build/
dist/
.model-artifact-promoter/
```

Create empty `tests/__init__.py` and `tests/unit/__init__.py`, then create `tests/unit/fakes.py`:

```python
class FakeRemoteError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code

    def get_http_status_code(self) -> int:
        return self.status_code


def mlflow_not_found_error() -> FakeRemoteError:
    return FakeRemoteError(404, "resource does not exist")


def mlflow_http_error(status_code: int) -> FakeRemoteError:
    return FakeRemoteError(status_code, f"remote status {status_code}")


def resource_already_exists_error() -> FakeRemoteError:
    return FakeRemoteError(409, "resource already exists")


def raise_or_return(value):
    if isinstance(value, Exception):
        raise value
    return value
```

Then create `tests/unit/test_models.py`:

```python
import pytest

from model_artifact_promoter.models import MetadataSelection, PromotionRequest


def test_request_normalizes_version_and_workspace_prefix():
    request = PromotionRequest(
        source_model_name="dev.ml.churn",
        source_model_version=5,
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Workspace/Users/team/promotions",
    )
    assert request.source_model_version == "5"
    assert request.destination_experiment_name == "/Users/team/promotions"


@pytest.mark.parametrize("value", ["", "   ", "1.2", "0", -1])
def test_request_rejects_invalid_versions(value):
    with pytest.raises(ValueError):
        PromotionRequest(
            source_model_name="dev.ml.churn",
            source_model_version=value,
            destination_model_name="prod.ml.churn",
            destination_experiment_name="/Users/team/promotions",
        )


def test_blank_expected_run_id_is_rejected_but_none_is_allowed():
    with pytest.raises(ValueError, match="expected_source_run_id"):
        PromotionRequest(
            source_model_name="dev.ml.churn",
            source_model_version=1,
            destination_model_name="prod.ml.churn",
            destination_experiment_name="/Users/team/promotions",
            expected_source_run_id=" ",
        )


def test_metadata_factories_are_explicit_and_immutable():
    selection = MetadataSelection.allowlisted(
        parameter_keys=("max_depth",),
        metric_keys=("accuracy",),
        run_tag_keys=("team",),
        model_version_tag_keys=("ticket",),
    )
    assert selection.mode.value == "allowlisted"
    assert selection.parameter_keys == ("max_depth",)
    with pytest.raises(Exception):
        selection.parameter_keys = ("changed",)
```

Add `tests/unit/test_errors.py`:

```python
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)


def test_promotion_error_serializes_stable_workflow_fields():
    error = PromotionError(
        code=PromotionErrorCode.REGISTRATION_TIMEOUT,
        phase=PromotionPhase.REGISTRATION,
        message="version did not become ready",
        retryable=True,
        resources=PartialResources(
            destination_run_id="run-1",
            destination_model_name="prod.ml.churn",
            destination_model_version="7",
        ),
    )
    assert error.to_dict() == {
        "code": "registration_timeout",
        "phase": "registration",
        "message": "version did not become ready",
        "retryable": True,
        "resources": {
            "source_workspace_id": None,
            "source_model_name": None,
            "source_model_version": None,
            "source_run_id": None,
            "destination_workspace_id": None,
            "destination_experiment_id": None,
            "destination_run_id": "run-1",
            "destination_model_name": "prod.ml.churn",
            "destination_model_version": "7",
            "transfer_dir": None,
        },
    }
```

- [ ] **Step 2: Install and verify the tests fail**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest tests/unit/test_models.py tests/unit/test_errors.py -v
```

Expected: collection fails because `models.py` and `errors.py` do not exist.

- [ ] **Step 3: Implement immutable public types**

Implement `models.py` with this normalization and these exact public fields:

```python
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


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
        if self.registration_timeout_seconds <= 0:
            raise ValueError("registration_timeout_seconds must be positive")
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
```

Implement `errors.py` with these complete enum values and serialization fields:

```python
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
```

- [ ] **Step 4: Run tests, build, and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_models.py tests/unit/test_errors.py -v
.venv/bin/python -m build
git add pyproject.toml .gitignore README.md src/model_artifact_promoter tests/unit
git commit -m "feat: add promoter public contracts"
```

Expected: tests pass and wheel plus source archive are created.

---

### Task 2: Explicit Workspace Connections and Preflight

**Files:**
- Create: `src/model_artifact_promoter/connections.py`
- Create: `src/model_artifact_promoter/preflight.py`
- Create: `tests/unit/test_connections.py`
- Create: `tests/unit/test_preflight.py`
- Modify: `src/model_artifact_promoter/__init__.py`

**Interfaces:**
- Consumes: Task 1 request and error types.
- Produces: `WorkspaceConnection.from_profile()`, `WorkspaceConnection.from_clients()`, `WorkspaceIdentity`, `PreflightContext`, and `run_preflight()`.

- [ ] **Step 1: Write failing connection and preflight tests**

```python
from unittest.mock import patch

import pytest

from model_artifact_promoter.connections import WorkspaceConnection


def test_profile_connection_configures_both_clients_explicitly():
    with patch("model_artifact_promoter.connections.MlflowClient") as mlflow_cls, patch(
        "model_artifact_promoter.connections.WorkspaceClient"
    ) as workspace_cls:
        connection = WorkspaceConnection.from_profile("source-sp")
    mlflow_cls.assert_called_once_with(
        tracking_uri="databricks://source-sp",
        registry_uri="databricks-uc://source-sp",
    )
    workspace_cls.assert_called_once_with(profile="source-sp")
    assert connection.profile == "source-sp"


def test_blank_profile_is_rejected_and_explicit_default_is_allowed():
    with pytest.raises(ValueError, match="profile"):
        WorkspaceConnection.from_profile(" ")
    with patch("model_artifact_promoter.connections.MlflowClient"), patch(
        "model_artifact_promoter.connections.WorkspaceClient"
    ):
        assert WorkspaceConnection.from_profile("DEFAULT").profile == "DEFAULT"
```

In `test_preflight.py`, use MagicMock clients with these concrete assertions:

```python
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from databricks.sdk.errors import NotFound

from model_artifact_promoter.errors import PromotionError, PromotionErrorCode, PromotionPhase
from model_artifact_promoter.models import PromotionRequest
from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.preflight import run_preflight
from tests.unit.fakes import resource_already_exists_error


@pytest.fixture
def request():
    return PromotionRequest(
        source_model_name="dev.ml.churn",
        source_model_version=5,
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
    )


@pytest.fixture
def connections():
    source = WorkspaceConnection(MagicMock(), MagicMock())
    destination = WorkspaceConnection(MagicMock(), MagicMock())
    for workspace_id, host, connection in (
        (11, "https://source.example", source),
        (22, "https://destination.example", destination),
    ):
        connection.workspace_client.current_user.me.return_value = SimpleNamespace(
            user_name="test@example.com"
        )
        connection.workspace_client.get_workspace_id.return_value = workspace_id
        connection.workspace_client.config.host = host
        connection.mlflow_client.search_experiments.return_value = []
    source.mlflow_client.get_registered_model.return_value = SimpleNamespace(
        name="dev.ml.churn"
    )
    destination.mlflow_client.search_model_versions.return_value = []
    return SimpleNamespace(source=source, destination=destination)


def test_missing_experiment_is_created_after_namespace_validation(request, connections):
    connections.destination.mlflow_client.get_experiment_by_name.return_value = None
    connections.destination.mlflow_client.create_experiment.return_value = "exp-22"
    context = run_preflight(request, connections.source, connections.destination)
    connections.destination.workspace_client.catalogs.get.assert_called_once_with("prod")
    connections.destination.workspace_client.schemas.get.assert_called_once_with("prod.ml")
    connections.destination.workspace_client.workspace.mkdirs.assert_called_once_with("/Users/team")
    assert context.destination_experiment_id == "exp-22"


def test_existing_experiment_is_reused(request, connections):
    connections.destination.mlflow_client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="existing-exp"
    )
    context = run_preflight(request, connections.source, connections.destination)
    assert context.destination_experiment_id == "existing-exp"
    connections.destination.mlflow_client.create_experiment.assert_not_called()


def test_missing_schema_is_structured_error(request, connections):
    connections.destination.workspace_client.schemas.get.side_effect = NotFound("missing")
    with pytest.raises(PromotionError) as raised:
        run_preflight(request, connections.source, connections.destination)
    assert raised.value.code is PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND
    assert raised.value.phase is PromotionPhase.PREFLIGHT


def test_experiment_create_race_is_reread(request, connections):
    client = connections.destination.mlflow_client
    client.get_experiment_by_name.side_effect = [None, SimpleNamespace(experiment_id="winner")]
    client.create_experiment.side_effect = resource_already_exists_error()
    assert run_preflight(request, connections.source, connections.destination).destination_experiment_id == "winner"
```

- [ ] **Step 2: Run tests and verify missing modules fail**

```bash
.venv/bin/python -m pytest tests/unit/test_connections.py tests/unit/test_preflight.py -v
```

Expected: collection fails for missing connection/preflight modules.

- [ ] **Step 3: Implement explicit connections**

```python
from dataclasses import dataclass
from urllib.parse import urlparse

from databricks.sdk import WorkspaceClient
from mlflow.tracking import MlflowClient


def normalize_host(host: str) -> str:
    parsed = urlparse(host if "://" in host else f"https://{host}")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}".rstrip("/")


@dataclass(frozen=True)
class WorkspaceConnection:
    mlflow_client: MlflowClient
    workspace_client: WorkspaceClient
    profile: str | None = None

    @classmethod
    def from_profile(cls, profile: str) -> "WorkspaceConnection":
        profile = profile.strip()
        if not profile:
            raise ValueError("profile must be non-empty")
        return cls(
            mlflow_client=MlflowClient(
                tracking_uri=f"databricks://{profile}",
                registry_uri=f"databricks-uc://{profile}",
            ),
            workspace_client=WorkspaceClient(profile=profile),
            profile=profile,
        )

    @classmethod
    def from_clients(
        cls,
        mlflow_client: MlflowClient,
        workspace_client: WorkspaceClient,
    ) -> "WorkspaceConnection":
        if not str(mlflow_client.tracking_uri).strip():
            raise ValueError("injected mlflow_client must expose a tracking_uri")
        return cls(mlflow_client=mlflow_client, workspace_client=workspace_client)
```

Compare an HTTP(S) MLflow tracking host to `workspace_client.config.host` when both are public. Skip comparison for `databricks://profile`, whose constructor already binds both clients to one explicit profile. Reject a detectable mismatch.

- [ ] **Step 4: Implement preflight and experiment setup**

```python
from dataclasses import dataclass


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
```

`run_preflight()` must:

1. Probe `current_user.me()`, `get_workspace_id()`, and `mlflow_client.search_experiments(max_results=1)` for both connections.
2. Exercise the source UC registry with `get_registered_model(request.source_model_name)` and the destination UC registry with an exact-name `search_model_versions()` probe. A missing destination model is allowed; authentication and permission failures are not.
3. Normalize both public hosts.
4. Parse catalog/schema from the validated destination model name.
5. Call destination `catalogs.get(catalog)` and `schemas.get(f"{catalog}.{schema}")`.
6. Reuse `get_experiment_by_name(name)` when present.
7. Otherwise call `workspace.mkdirs()` for the parent and `create_experiment(name)`.
8. On a create race, re-read the experiment.
9. Map authentication, permission, missing source registry, and missing namespace errors to `PromotionError` in phase `PREFLIGHT`.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_connections.py tests/unit/test_preflight.py -v
git add src/model_artifact_promoter/connections.py src/model_artifact_promoter/preflight.py src/model_artifact_promoter/__init__.py tests/unit/test_connections.py tests/unit/test_preflight.py
git commit -m "feat: add explicit workspace preflight"
```

---

### Task 3: Bounded Retry Policy for Safe Operations

**Files:**
- Create: `src/model_artifact_promoter/retry.py`
- Create: `tests/unit/test_retry.py`

**Interfaces:**
- Consumes: zero-argument callables used for reads/downloads/uploads.
- Produces: `RetryPolicy`, `DEFAULT_RETRY_POLICY`, `is_transient_exception()`, and `call_with_retry()`.

- [ ] **Step 1: Write deterministic failing tests**

```python
import requests

from model_artifact_promoter.retry import RetryPolicy, call_with_retry


def test_transient_failure_retries_with_bounded_backoff():
    outcomes = [requests.ConnectionError("network"), "ok"]
    sleeps = []

    def operation():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = call_with_retry(
        operation,
        policy=RetryPolicy(max_attempts=3, max_elapsed_seconds=30, base_delay=1, max_delay=4),
        sleep=sleeps.append,
        monotonic=lambda: 0,
        random_value=lambda: 0,
    )
    assert result == "ok"
    assert sleeps == [1]


def test_non_transient_failure_is_not_retried():
    calls = 0

    def operation():
        nonlocal calls
        calls += 1
        raise ValueError("invalid model")

    try:
        call_with_retry(operation, sleep=lambda delay: None)
    except ValueError:
        pass
    assert calls == 1
```

Add these deterministic cases in the same module:

```python
def raise_or_return(value):
    if isinstance(value, Exception):
        raise value
    return value


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_http_status_is_retried(status):
    error = SimpleNamespace(status_code=status)
    assert is_transient_exception(error) is True


def test_retry_after_is_respected():
    error = requests.HTTPError(response=SimpleNamespace(status_code=429, headers={"Retry-After": "3"}))
    outcomes = [error, "ok"]
    sleeps = []
    assert call_with_retry(
        lambda: raise_or_return(outcomes.pop(0)),
        sleep=sleeps.append,
        monotonic=lambda: 0,
        random_value=lambda: 0,
    ) == "ok"
    assert sleeps == [3]


def test_attempt_budget_reraises_last_error():
    error = requests.ConnectionError("offline")
    with pytest.raises(requests.ConnectionError, match="offline"):
        call_with_retry(
            lambda: raise_or_return(error),
            policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=30),
            sleep=lambda delay: None,
            monotonic=lambda: 0,
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RetryPolicy(max_attempts=0),
        lambda: RetryPolicy(max_elapsed_seconds=-1),
        lambda: RetryPolicy(base_delay=-1),
        lambda: RetryPolicy(base_delay=2, max_delay=1),
    ],
)
def test_invalid_policy_is_rejected(factory):
    with pytest.raises(ValueError):
        factory()
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_retry.py -v
```

- [ ] **Step 3: Implement retry classification and backoff**

```python
from dataclasses import dataclass
import random
import time
from typing import Callable, TypeVar

import requests

T = TypeVar("T")
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    max_elapsed_seconds: float = 60
    base_delay: float = 0.5
    max_delay: float = 8


DEFAULT_RETRY_POLICY = RetryPolicy()


def _status_code(exc: Exception) -> int | None:
    getter = getattr(exc, "get_http_status_code", None)
    if callable(getter):
        return getter()
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return getattr(getattr(exc, "response", None), "status_code", None)


def is_transient_exception(exc: Exception) -> bool:
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    return _status_code(exc) in TRANSIENT_HTTP_STATUSES


def call_with_retry(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    random_value: Callable[[], float] = random.random,
) -> T:
    started = monotonic()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            elapsed = monotonic() - started
            if not is_transient_exception(exc) or attempt == policy.max_attempts:
                raise
            delay = min(policy.base_delay * (2 ** (attempt - 1)), policy.max_delay)
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", {}) or {}
            if headers.get("Retry-After") is not None:
                delay = max(delay, float(headers["Retry-After"]))
            delay += delay * 0.2 * random_value()
            if elapsed + delay > policy.max_elapsed_seconds:
                raise
            sleep(delay)
    raise AssertionError("retry loop exited unexpectedly")
```

Validate policy values in `__post_init__`. Later tasks may use this only for operations declared safe in the spec; never wrap run or model-version creation.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_retry.py -v
git add src/model_artifact_promoter/retry.py tests/unit/test_retry.py
git commit -m "feat: add bounded transient retries"
```

---

### Task 4: Metadata Selection and Exact Metric Histories

**Files:**
- Create: `src/model_artifact_promoter/metadata.py`
- Create: `tests/unit/test_metadata.py`

**Interfaces:**
- Consumes: `MetadataSelection` plus public MLflow entities.
- Produces: `MetricRecord`, `SelectedMetadata`, `select_metadata()`, and `assert_run_metadata_matches()`.

- [ ] **Step 1: Write failing metadata tests**

```python
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mlflow.entities import Metric

from model_artifact_promoter.metadata import select_metadata
from model_artifact_promoter.models import MetadataSelection


def source_entities():
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="run-1"),
        data=SimpleNamespace(
            params={"max_depth": "4", "unused": "x"},
            metrics={"accuracy": 0.9, "loss": 0.2},
            tags={"team": "risk", "mlflow.runName": "training", "databricks.jobId": "9"},
        ),
    )
    registered_model = SimpleNamespace(description="Churn model")
    model_version = SimpleNamespace(description="Approved candidate", tags={"ticket": "CHG-7"})
    return run, registered_model, model_version


def test_allowlist_copies_full_metric_history_and_exact_keys():
    client = MagicMock()
    client.get_metric_history.return_value = [
        Metric("accuracy", 0.8, 1000, 0),
        Metric("accuracy", 0.9, 2000, 1),
    ]
    run, registered_model, model_version = source_entities()
    selected = select_metadata(
        client,
        run,
        registered_model,
        model_version,
        MetadataSelection.allowlisted(
            parameter_keys=("max_depth",),
            metric_keys=("accuracy",),
            run_tag_keys=("team",),
            model_version_tag_keys=("ticket",),
        ),
    )
    assert selected.params == {"max_depth": "4"}
    assert [point.step for point in selected.metrics["accuracy"]] == [0, 1]
    assert selected.run_tags == {"team": "risk"}
    assert selected.model_version_tags == {"ticket": "CHG-7"}


def test_essential_copies_descriptions_but_no_run_metadata():
    run, registered_model, model_version = source_entities()
    selected = select_metadata(
        MagicMock(), run, registered_model, model_version, MetadataSelection.essential()
    )
    assert selected.params == {}
    assert selected.metrics == {}
    assert selected.run_tags == {}
    assert selected.registered_model_description == "Churn model"
    assert selected.model_version_description == "Approved candidate"


def test_missing_allowlisted_key_is_an_error():
    run, registered_model, model_version = source_entities()
    with pytest.raises(KeyError, match="missing_param"):
        select_metadata(
            MagicMock(),
            run,
            registered_model,
            model_version,
            MetadataSelection.allowlisted(parameter_keys=("missing_param",)),
        )
```

Add this all-user-defined test:

```python
def test_all_user_defined_filters_protected_tags_and_fetches_every_history():
    client = MagicMock()
    client.get_metric_history.side_effect = lambda run_id, key: [
        Metric(key, {"accuracy": 0.9, "loss": 0.2}[key], 1000, 0)
    ]
    run, registered_model, model_version = source_entities()
    run.data.tags["model_artifact_promoter.attempt_id"] = "source-internal"
    selected = select_metadata(
        client,
        run,
        registered_model,
        model_version,
        MetadataSelection.all_user_defined(),
    )
    assert selected.params == {"max_depth": "4", "unused": "x"}
    assert set(selected.metrics) == {"accuracy", "loss"}
    assert selected.run_tags == {"team": "risk"}
    assert client.get_metric_history.call_count == 2
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_metadata.py -v
```

- [ ] **Step 3: Implement serializable selected metadata**

```python
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping

from mlflow.entities import Metric

PROTECTED_TAG_PREFIXES = ("mlflow.", "databricks.", "model_artifact_promoter.")


@dataclass(frozen=True)
class MetricRecord:
    key: str
    value: float
    timestamp: int
    step: int

    @classmethod
    def from_mlflow(cls, metric: Metric) -> "MetricRecord":
        return cls(metric.key, metric.value, metric.timestamp, metric.step)


@dataclass(frozen=True)
class SelectedMetadata:
    params: Mapping[str, str]
    metrics: Mapping[str, tuple[MetricRecord, ...]]
    run_tags: Mapping[str, str]
    model_version_tags: Mapping[str, str]
    registered_model_description: str | None
    model_version_description: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "metrics", MappingProxyType({key: tuple(value) for key, value in self.metrics.items()}))
        object.__setattr__(self, "run_tags", MappingProxyType(dict(self.run_tags)))
        object.__setattr__(self, "model_version_tags", MappingProxyType(dict(self.model_version_tags)))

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
```

Derive selected key sets from the mode, validate every allowlisted key, filter protected tags in every mode, and call `get_metric_history()` per selected metric. Sort histories by `(timestamp, step, value)` without removing points. `assert_run_metadata_matches()` compares exact selected params/tags and complete histories.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_metadata.py -v
git add src/model_artifact_promoter/metadata.py tests/unit/test_metadata.py
git commit -m "feat: add metadata selection policies"
```

---

### Task 5: Provenance, Artifact Validation, and Transfer Manifests

**Files:**
- Create: `src/model_artifact_promoter/provenance.py`
- Create: `src/model_artifact_promoter/manifest.py`
- Create: `tests/unit/conftest.py`
- Create: `tests/unit/test_provenance.py`
- Create: `tests/unit/test_manifest.py`

**Interfaces:**
- Consumes: `SourceReference` and `SelectedMetadata`.
- Produces: reserved tag constants, `compute_promotion_id(source: SourceReference, destination_model_name: str) -> str`, `provenance_tags(*, source: SourceReference, promotion_id: str, attempt_id: str, manifest_sha256: str, manifest_schema_version: int, package_version: str, promotion_timestamp: str, forced: bool) -> dict[str, str]`, `installed_package_version()`, `FileDigest`, `TransferManifest`, `TransferBundle`, `create_bundle()`, `load_verified_bundle()`, and `verify_tree()`.

- [ ] **Step 1: Write failing provenance and bundle tests**

Create `tests/unit/conftest.py` with reusable immutable values:

```python
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.manifest import create_bundle
from model_artifact_promoter.metadata import SelectedMetadata
from model_artifact_promoter.models import PromotionRequest, SourceReference
from model_artifact_promoter.preflight import WorkspaceIdentity


@pytest.fixture
def source_reference():
    return SourceReference(
        workspace_id=11,
        host="https://source.example",
        model_name="dev.ml.churn",
        model_version="5",
        run_id="run-5",
    )


@pytest.fixture
def selected_metadata():
    return SelectedMetadata(
        params={},
        metrics={},
        run_tags={},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Candidate",
    )


@pytest.fixture
def request():
    return PromotionRequest(
        source_model_name="dev.ml.churn",
        source_model_version=5,
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
    )


@pytest.fixture
def source_identity():
    return WorkspaceIdentity(workspace_id=11, host="https://source.example")


@pytest.fixture
def source_connection():
    return WorkspaceConnection(MagicMock(), MagicMock())


@pytest.fixture
def destination_connection():
    return WorkspaceConnection(MagicMock(), MagicMock())


@pytest.fixture
def connections(source_connection, destination_connection):
    return SimpleNamespace(source=source_connection, destination=destination_connection)


@pytest.fixture
def bundle(tmp_path, source_reference, selected_metadata):
    source_dir = tmp_path / "source-model"
    source_dir.mkdir()
    source_dir.joinpath("MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n",
        encoding="utf-8",
    )
    source_dir.joinpath("weights.bin").write_bytes(b"weights")
    return create_bundle(
        source_dir=source_dir,
        bundle_root=tmp_path / "bundle",
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
        created_at="2026-09-15T12:00:00+00:00",
    )
```

```python
import pytest

from model_artifact_promoter.manifest import create_bundle, load_verified_bundle
from model_artifact_promoter.provenance import compute_promotion_id


def test_promotion_id_is_stable_and_destination_specific(source_reference):
    first = compute_promotion_id(source_reference, "prod.ml.churn")
    second = compute_promotion_id(source_reference, "prod.ml.churn")
    changed = compute_promotion_id(source_reference, "prod.ml.churn_v2")
    assert first == second
    assert first != changed
    assert len(first) == 64


def test_bundle_inventory_and_checksum_verification(tmp_path, source_reference, selected_metadata):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n"
    )
    (source_dir / "weights.bin").write_bytes(b"weights")
    bundle = create_bundle(
        source_dir=source_dir,
        bundle_root=tmp_path / "bundle",
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
    )
    assert [item.relative_path for item in bundle.manifest.files] == ["MLmodel", "weights.bin"]
    assert load_verified_bundle(bundle.root).manifest_sha256 == bundle.manifest_sha256


def test_corrupt_bundle_is_rejected(valid_bundle):
    (valid_bundle.model_dir / "weights.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_verified_bundle(valid_bundle.root)
```

Add these concrete validation tests:

```python
@pytest.mark.parametrize("contents", [None, "", "[not-a-mapping]"])
def test_invalid_mlmodel_is_rejected(tmp_path, source_reference, selected_metadata, contents):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    if contents is not None:
        (source_dir / "MLmodel").write_text(contents)
    with pytest.raises(ValueError, match="MLmodel"):
        build_test_bundle(source_dir, tmp_path / "bundle", source_reference, selected_metadata)


def test_symbolic_link_is_rejected(tmp_path, source_reference, selected_metadata):
    source_dir = valid_source_tree(tmp_path)
    (source_dir / "linked").symlink_to(source_dir / "weights.bin")
    with pytest.raises(ValueError, match="symbolic link"):
        build_test_bundle(source_dir, tmp_path / "bundle", source_reference, selected_metadata)


@pytest.mark.parametrize("mutation", ["add_file", "remove_file", "edit_manifest"])
def test_bundle_mutation_is_rejected(valid_bundle, mutation):
    if mutation == "add_file":
        (valid_bundle.model_dir / "extra.bin").write_bytes(b"extra")
    elif mutation == "remove_file":
        (valid_bundle.model_dir / "weights.bin").unlink()
    else:
        valid_bundle.root.joinpath("manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        load_verified_bundle(valid_bundle.root)


def test_verified_existing_bundle_is_reused(valid_bundle):
    loaded = load_verified_bundle(valid_bundle.root)
    assert loaded.root == valid_bundle.root
    assert loaded.manifest_sha256 == valid_bundle.manifest_sha256


def test_explicit_manifest_identity_is_stable_across_rebuilds(
    tmp_path, source_reference, selected_metadata
):
    source_dir = valid_source_tree(tmp_path)
    arguments = {
        "source_dir": source_dir,
        "source": source_reference,
        "source_artifact_uri": "dbfs:/model/artifacts",
        "destination_model_name": "prod.ml.churn",
        "destination_experiment_name": "/Users/team/promotions",
        "metadata": selected_metadata,
        "package_version": "0.1.0",
        "created_at": "2026-09-15T12:00:00+00:00",
    }
    first = create_bundle(bundle_root=tmp_path / "first", **arguments)
    second = create_bundle(bundle_root=tmp_path / "second", **arguments)
    assert first.manifest_sha256 == second.manifest_sha256
```

Use these exact local helpers and fixture in `test_manifest.py`:

```python
def valid_source_tree(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir(exist_ok=True)
    source_dir.joinpath("MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n",
        encoding="utf-8",
    )
    source_dir.joinpath("weights.bin").write_bytes(b"weights")
    return source_dir


def build_test_bundle(source_dir, bundle_root, source_reference, selected_metadata):
    return create_bundle(
        source_dir=source_dir,
        bundle_root=bundle_root,
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
        created_at="2026-09-15T12:00:00+00:00",
    )


@pytest.fixture
def valid_bundle(tmp_path, source_reference, selected_metadata):
    return build_test_bundle(
        valid_source_tree(tmp_path),
        tmp_path / "bundle",
        source_reference,
        selected_metadata,
    )
```

The symlink test provides path-confinement coverage because resolved symlink targets are rejected before copying.

- [ ] **Step 2: Run and confirm both modules are missing**

```bash
.venv/bin/python -m pytest tests/unit/test_provenance.py tests/unit/test_manifest.py -v
```

- [ ] **Step 3: Implement deterministic provenance**

Use exact tags:

```python
TAG_PREFIX = "model_artifact_promoter."
TAG_PROMOTION_ID = f"{TAG_PREFIX}promotion_id"
TAG_ATTEMPT_ID = f"{TAG_PREFIX}attempt_id"
TAG_ATTEMPT_KIND = f"{TAG_PREFIX}attempt_kind"
TAG_SOURCE_WORKSPACE_ID = f"{TAG_PREFIX}source_workspace_id"
TAG_SOURCE_HOST = f"{TAG_PREFIX}source_host"
TAG_SOURCE_MODEL_NAME = f"{TAG_PREFIX}source_model_name"
TAG_SOURCE_MODEL_VERSION = f"{TAG_PREFIX}source_model_version"
TAG_SOURCE_RUN_ID = f"{TAG_PREFIX}source_run_id"
TAG_MANIFEST_SHA256 = f"{TAG_PREFIX}manifest_sha256"
TAG_MANIFEST_SCHEMA_VERSION = f"{TAG_PREFIX}manifest_schema_version"
TAG_PROMOTION_TIMESTAMP = f"{TAG_PREFIX}promotion_timestamp"
TAG_TRANSFER_STATE = f"{TAG_PREFIX}transfer_state"
TAG_PACKAGE_VERSION = f"{TAG_PREFIX}package_version"
```

Compute SHA-256 over compact, sorted JSON containing source workspace ID, host, model name, model version, run ID, and destination model name. `provenance_tags()` returns only string values, includes the bundle's manifest schema, package version, and creation timestamp, and marks attempt kind `normal` or `forced`.

- [ ] **Step 4: Implement versioned bundles**

```python
@dataclass(frozen=True)
class FileDigest:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class TransferManifest:
    schema_version: int
    package_version: str
    promotion_id: str
    created_at: str
    source: Mapping[str, object]
    destination: Mapping[str, str]
    metadata: Mapping[str, object]
    files: tuple[FileDigest, ...]


@dataclass(frozen=True)
class TransferBundle:
    root: Path
    model_dir: Path
    manifest: TransferManifest
    manifest_sha256: str
```

Define `MANIFEST_SCHEMA_VERSION = 1`. Canonicalize with `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`. Inventory sorted relative paths and hash in 1 MiB chunks. Reject symlinks before copying, ensure all resolved paths remain under the root, and require root `MLmodel` to be a non-empty YAML mapping. Existing bundle directories must pass complete manifest/file verification and match promotion/destination fields; never overwrite unverified content. `load_verified_bundle()` raises a validation error naming every unsupported schema version rather than guessing an upgrade; the orchestration boundary maps it to structured `INVALID_MODEL_ARTIFACT`.

Deep-freeze manifest mappings in `__post_init__`: dictionaries become `MappingProxyType`, lists become tuples, and scalar JSON values remain unchanged. `to_dict()` deep-thaws mappings/tuples into ordinary dictionaries/lists, and `from_dict()` reconstructs the immutable form. This keeps in-process bundle state immutable while preserving canonical JSON serialization.

`create_bundle()` accepts `created_at: str | None = None`; generate it with `datetime.now(timezone.utc).isoformat()` only when no stable value is supplied. Implement `installed_package_version()` as `importlib.metadata.version("model-artifact-promoter")`; callers pass its result to the required `package_version` argument. Write `manifest.json` and its canonical digest to `manifest.sha256`; `load_verified_bundle()` must verify the sidecar before trusting any manifest fields. Retries reuse the manifest schema, package version, and creation timestamp recorded on a prior run/version so identical promotion content yields the identical manifest SHA-256.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_provenance.py tests/unit/test_manifest.py -v
git add src/model_artifact_promoter/provenance.py src/model_artifact_promoter/manifest.py tests/unit/conftest.py tests/unit/test_provenance.py tests/unit/test_manifest.py
git commit -m "feat: add verified transfer bundles"
```

---

### Task 6: Exact Source Resolution and Download

**Files:**
- Create: `src/model_artifact_promoter/source.py`
- Create: `tests/unit/test_source.py`

**Interfaces:**
- Consumes: request, connection, workspace identity, metadata selection, and retry APIs.
- Produces: `ResolvedSource`, `resolve_source(request, connection, identity)`, and `download_source_artifact(resolved, connection, destination_dir, *, downloader, retry_policy, sleep)`.

- [ ] **Step 1: Write failing source tests**

```python
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.retry import RetryPolicy
from model_artifact_promoter.source import ResolvedSource, download_source_artifact, resolve_source
from tests.unit.fakes import mlflow_http_error, mlflow_not_found_error, raise_or_return


def fake_run(run_id):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id),
        data=SimpleNamespace(params={}, metrics={}, tags={}),
    )


@pytest.fixture
def resolved_source(source_reference, selected_metadata):
    return ResolvedSource(
        reference=source_reference,
        artifact_uri="dbfs:/logged/model",
        metadata=selected_metadata,
    )


def test_resolve_uses_exact_version_and_run(request, source_connection, source_identity):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id="run-5", description="Candidate", tags={}
    )
    source_connection.mlflow_client.get_registered_model.return_value = SimpleNamespace(
        description="Churn"
    )
    source_connection.mlflow_client.get_run.return_value = fake_run("run-5")
    source_connection.mlflow_client.get_model_version_download_uri.return_value = "dbfs:/logged/model"
    resolved = resolve_source(request, source_connection, source_identity)
    assert resolved.reference.run_id == "run-5"
    assert resolved.artifact_uri == "dbfs:/logged/model"
    source_connection.mlflow_client.get_model_version.assert_called_once_with(
        request.source_model_name, "5"
    )


def test_expected_run_mismatch_fails_before_download(request, source_connection, source_identity):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id="actual-run", description=None, tags={}
    )
    guarded = replace(request, expected_source_run_id="expected-run")
    with pytest.raises(PromotionError) as raised:
        resolve_source(guarded, source_connection, source_identity)
    assert raised.value.code is PromotionErrorCode.SOURCE_RUN_MISMATCH


def test_download_uses_public_helper_and_explicit_tracking_uri(
    tmp_path, resolved_source, source_connection
):
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    downloader = MagicMock(return_value=str(downloaded))
    path = download_source_artifact(
        resolved_source,
        source_connection,
        tmp_path,
        downloader=downloader,
    )
    downloader.assert_called_once_with(
        artifact_uri=resolved_source.artifact_uri,
        dst_path=str(tmp_path),
        tracking_uri=source_connection.mlflow_client.tracking_uri,
    )
    assert path == downloaded
```

Add these failure-path tests, using parameterized public exception fixtures for the three remote failures:

```python
def test_source_without_run_id_is_rejected(request, source_connection, source_identity):
    source_connection.mlflow_client.get_model_version.return_value = SimpleNamespace(
        run_id=None, description=None, tags={}
    )
    with pytest.raises(PromotionError) as raised:
        resolve_source(request, source_connection, source_identity)
    assert raised.value.code is PromotionErrorCode.SOURCE_NOT_FOUND


@pytest.mark.parametrize(
    ("remote_error", "expected_code"),
    [
        (mlflow_not_found_error(), PromotionErrorCode.SOURCE_NOT_FOUND),
        (mlflow_http_error(401), PromotionErrorCode.AUTHENTICATION_FAILED),
        (mlflow_http_error(403), PromotionErrorCode.PERMISSION_DENIED),
    ],
)
def test_source_remote_errors_are_classified(
    request, source_connection, source_identity, remote_error, expected_code
):
    source_connection.mlflow_client.get_model_version.side_effect = remote_error
    with pytest.raises(PromotionError) as raised:
        resolve_source(request, source_connection, source_identity)
    assert raised.value.code is expected_code


def test_download_requires_existing_directory(tmp_path, resolved_source, source_connection):
    with pytest.raises(PromotionError) as raised:
        download_source_artifact(
            resolved_source,
            source_connection,
            tmp_path,
            downloader=lambda **kwargs: str(tmp_path / "missing"),
        )
    assert raised.value.code is PromotionErrorCode.ARTIFACT_DOWNLOAD_FAILED


def test_transient_download_is_retried(tmp_path, resolved_source, source_connection):
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    outcomes = [requests.ConnectionError("retry"), str(downloaded)]
    result = download_source_artifact(
        resolved_source,
        source_connection,
        tmp_path,
        downloader=lambda **kwargs: raise_or_return(outcomes.pop(0)),
        retry_policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )
    assert result == downloaded
```

The shared fake errors expose only `get_http_status_code()` and `status_code`; production classification must depend on those public surfaces, not private MLflow fields.

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_source.py -v
```

- [ ] **Step 3: Implement resolution and download**

```python
@dataclass(frozen=True)
class ResolvedSource:
    reference: SourceReference
    artifact_uri: str
    metadata: SelectedMetadata
```

`resolve_source()` calls public `get_model_version(name, version)`, validates the optional expected run ID using `is not None`, rejects missing run IDs, fetches registered model/run details, calls `select_metadata()`, and resolves `get_model_version_download_uri()`. Map source errors to phase `SOURCE_READ`.

`download_source_artifact()` wraps only `mlflow.artifacts.download_artifacts(artifact_uri=resolved.artifact_uri, dst_path=str(destination_dir), tracking_uri=connection.mlflow_client.tracking_uri)` in `call_with_retry()`, requires an existing returned directory, and chains exhausted failures into `ARTIFACT_DOWNLOAD_FAILED`.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_source.py -v
git add src/model_artifact_promoter/source.py tests/unit/test_source.py
git commit -m "feat: resolve exact source model versions"
```

---

### Task 7: Destination Run Transfer and Model Container

**Files:**
- Create: `src/model_artifact_promoter/destination.py`
- Create: `tests/unit/test_destination.py`

**Interfaces:**
- Consumes: bundle, metadata, provenance, connection, retry, and error APIs.
- Produces: `DestinationRun`, `write_destination_run(*, bundle, connection, experiment_id, attempt_id, forced, retry_policy, sleep)`, `verify_destination_run(*, bundle, connection, run_id)`, `mark_run_failed(connection, run_id)`, and `ensure_registered_model(*, bundle, connection, model_name)`.

- [ ] **Step 1: Write failing destination tests**

```python
import shutil
from types import SimpleNamespace

import pytest
import requests

from model_artifact_promoter.destination import ensure_registered_model, write_destination_run
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.manifest import create_bundle
from model_artifact_promoter.metadata import MetricRecord, SelectedMetadata
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import TAG_TRANSFER_STATE, provenance_tags
from model_artifact_promoter.retry import RetryPolicy
from tests.unit.fakes import mlflow_not_found_error, resource_already_exists_error


def source_from_bundle(bundle):
    value = bundle.manifest.source
    return SourceReference(
        workspace_id=int(value["workspace_id"]),
        host=str(value["host"]),
        model_name=str(value["model_name"]),
        model_version=str(value["model_version"]),
        run_id=str(value["run_id"]),
    )


def expected_run_tags(bundle):
    tags = provenance_tags(
        source=source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id="attempt-1",
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=False,
    )
    tags.update(bundle.manifest.metadata["run_tags"])
    tags[TAG_TRANSFER_STATE] = "VERIFIED"
    return tags


def destination_run_with_selected_metadata(run_id, bundle):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, experiment_id="dst-exp", status="FINISHED"),
        data=SimpleNamespace(
            params=dict(bundle.manifest.metadata["params"]),
            metrics={},
            tags=expected_run_tags(bundle),
        ),
    )


def configure_created_run(connection, run_id):
    connection.mlflow_client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, experiment_id="dst-exp")
    )


def configure_successful_transfer(connection, bundle):
    configure_created_run(connection, "dst-run")
    connection.mlflow_client.download_artifacts.return_value = str(bundle.model_dir)
    connection.mlflow_client.get_run.return_value = (
        destination_run_with_selected_metadata("dst-run", bundle)
    )
    histories = bundle.manifest.metadata["metrics"]
    connection.mlflow_client.get_metric_history.side_effect = lambda run_id, key: [
        MetricRecord(**point) for point in histories[key]
    ]


def existing_model(description):
    return SimpleNamespace(name="prod.ml.churn", description=description, tags={})


def corrupt_copy(bundle):
    copied = bundle.root.parent / "corrupt-model"
    shutil.copytree(bundle.model_dir, copied)
    copied.joinpath("weights.bin").write_bytes(b"corrupt")
    return copied


def bundle_with_metric_points(bundle, count):
    points = tuple(
        MetricRecord("accuracy", float(index), 1000 + index, index)
        for index in range(count)
    )
    metadata = SelectedMetadata(
        params={},
        metrics={"accuracy": points},
        run_tags={},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Candidate",
    )
    return create_bundle(
        source_dir=bundle.model_dir,
        bundle_root=bundle.root.parent / "populated-bundle",
        source=source_from_bundle(bundle),
        source_artifact_uri=str(bundle.manifest.source["artifact_uri"]),
        destination_model_name=str(bundle.manifest.destination["model_name"]),
        destination_experiment_name=str(bundle.manifest.destination["experiment_name"]),
        metadata=metadata,
        package_version=bundle.manifest.package_version,
        created_at=bundle.manifest.created_at,
    )


def test_complete_transfer_finishes_destination_run(bundle, destination_connection):
    client = destination_connection.mlflow_client
    client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="dst-run", experiment_id="dst-exp")
    )
    client.download_artifacts.return_value = str(bundle.model_dir)
    client.get_run.return_value = destination_run_with_selected_metadata("dst-run", bundle)
    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )
    assert result.run_id == "dst-run"
    client.log_artifacts.assert_called_once_with(
        "dst-run", str(bundle.model_dir), artifact_path="model"
    )
    client.set_terminated.assert_called_once_with("dst-run", status="FINISHED")


def test_partial_upload_marks_run_failed(bundle, destination_connection):
    client = destination_connection.mlflow_client
    client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="dst-run", experiment_id="dst-exp")
    )
    client.log_artifacts.side_effect = OSError("upload stopped")
    with pytest.raises(Exception):
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )
    client.set_terminated.assert_called_once_with("dst-run", status="FAILED")
```

Add the following focused cases:

```python
def test_metadata_batches_never_exceed_one_hundred(bundle, destination_connection):
    populated = bundle_with_metric_points(bundle, count=205)
    configure_successful_transfer(destination_connection, populated)
    write_destination_run(
        bundle=populated,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )
    metric_batches = [
        call.kwargs["metrics"]
        for call in destination_connection.mlflow_client.log_batch.call_args_list
        if call.kwargs.get("metrics")
    ]
    assert [len(batch) for batch in metric_batches] == [100, 100, 5]
    first = metric_batches[0][0]
    assert (first.timestamp, first.step) == (1000, 0)


def test_post_upload_checksum_mismatch_marks_failed(bundle, destination_connection):
    configure_created_run(destination_connection, "dst-run")
    destination_connection.mlflow_client.download_artifacts.return_value = str(corrupt_copy(bundle))
    with pytest.raises(PromotionError) as raised:
        write_destination_run(
            bundle=bundle,
            connection=destination_connection,
            experiment_id="dst-exp",
            attempt_id="attempt-1",
            forced=False,
        )
    assert raised.value.code is PromotionErrorCode.CHECKSUM_MISMATCH
    destination_connection.mlflow_client.set_terminated.assert_called_with("dst-run", status="FAILED")


def test_transient_upload_is_retried(bundle, destination_connection):
    configure_successful_transfer(destination_connection, bundle)
    destination_connection.mlflow_client.log_artifacts.side_effect = [
        requests.ConnectionError("retry"),
        None,
    ]
    write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
        retry_policy=RetryPolicy(max_attempts=2, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )
    assert destination_connection.mlflow_client.log_artifacts.call_count == 2


def test_ambiguous_run_create_reconciles_without_second_create(bundle, destination_connection):
    client = destination_connection.mlflow_client
    client.create_run.side_effect = requests.ConnectionError("response lost")
    client.search_runs.return_value = [destination_run_with_selected_metadata("dst-run", bundle)]
    client.download_artifacts.return_value = str(bundle.model_dir)
    result = write_destination_run(
        bundle=bundle,
        connection=destination_connection,
        experiment_id="dst-exp",
        attempt_id="attempt-1",
        forced=False,
    )
    assert result.run_id == "dst-run"
    client.create_run.assert_called_once()


def test_missing_model_is_created_with_source_description(bundle, destination_connection):
    destination_connection.mlflow_client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        existing_model("Source description"),
    ]
    ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )
    destination_connection.mlflow_client.create_registered_model.assert_called_once_with(
        "prod.ml.churn", description="Source description"
    )


def test_existing_model_is_not_updated(bundle, destination_connection):
    destination_connection.mlflow_client.get_registered_model.return_value = existing_model(
        "Destination-owned"
    )
    ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )
    destination_connection.mlflow_client.create_registered_model.assert_not_called()
    destination_connection.mlflow_client.update_registered_model.assert_not_called()
```

Use this create-race test. `configure_successful_transfer()` above supplies the exact parameter, tag, and full metric histories consumed by `assert_run_metadata_matches()`:

```python
def test_model_create_race_rereads_winner(bundle, destination_connection):
    client = destination_connection.mlflow_client
    client.get_registered_model.side_effect = [
        mlflow_not_found_error(),
        existing_model("winner"),
    ]
    client.create_registered_model.side_effect = resource_already_exists_error()
    ensure_registered_model(
        bundle=bundle,
        connection=destination_connection,
        model_name="prod.ml.churn",
    )
    assert client.get_registered_model.call_count == 2
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_destination.py -v
```

- [ ] **Step 3: Implement destination transfer**

```python
@dataclass(frozen=True)
class DestinationRun:
    experiment_id: str
    run_id: str
    attempt_id: str
```

`write_destination_run()` must:

1. Merge selected run tags with provenance and `transfer_state=UPLOADING`.
2. Call `create_run()` once without a retry wrapper. If the response is transient or ambiguous, search the destination experiment by the exact attempt-ID tag: continue with exactly one matching run, raise `DESTINATION_CONFLICT` for multiple matches, or raise a retryable `DESTINATION_WRITE_FAILED` when no match is visible. Never issue a second create call in the same attempt.
3. Convert metadata to public `Param`, `Metric`, and `RunTag` entities.
4. Write deterministic batches of at most 100 entities.
5. Verify selected metadata before registration.
6. Retry `log_artifacts(run_id, model_dir, artifact_path="model")` only via Task 3.
7. Download run artifact `model` and call `verify_tree()`.
8. Set and verify `transfer_state=VERIFIED`.
9. Mark `FINISHED` only after every check passes.
10. On failure before finish, best-effort mark `FAILED`, preserve the original cause, and raise a structured destination-phase error.

`verify_destination_run()` rechecks provenance, selected metadata, transfer state, and artifacts for resume. `ensure_registered_model()` reads first, creates only on not-found with the source description, handles resource-exists and ambiguous create responses by re-reading, and never updates an existing container.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_destination.py -v
git add src/model_artifact_promoter/destination.py tests/unit/test_destination.py
git commit -m "feat: transfer verified destination runs"
```

---

### Task 8: Registration and Registered-Artifact Verification

**Files:**
- Create: `src/model_artifact_promoter/registration.py`
- Create: `tests/unit/test_registration.py`

**Interfaces:**
- Consumes: bundle, destination run, request, connection, provenance, errors, and safe retry.
- Produces: `RegisteredDestination`, `register_and_verify(*, bundle, destination_run, request, connection, downloader, sleep, monotonic)`, `resume_and_verify(*, bundle, model_version, expected_run_id, request, connection, downloader, sleep, monotonic)`, and `verify_existing_ready_version()` with the same resume signature.

- [ ] **Step 1: Write failing registration tests**

```python
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.models import SourceReference
from model_artifact_promoter.provenance import provenance_tags
from model_artifact_promoter.registration import (
    register_and_verify,
    resume_and_verify,
    verify_existing_ready_version,
)


def version(number, status, tags, description="Candidate"):
    return SimpleNamespace(
        version=number,
        status=status,
        tags=tags,
        run_id="dst-run",
        description=description,
    )


def source_from_bundle(bundle):
    value = bundle.manifest.source
    return SourceReference(
        workspace_id=int(value["workspace_id"]),
        host=str(value["host"]),
        model_name=str(value["model_name"]),
        model_version=str(value["model_version"]),
        run_id=str(value["run_id"]),
    )


def expected_version_tags(bundle):
    return provenance_tags(
        source=source_from_bundle(bundle),
        promotion_id=bundle.manifest.promotion_id,
        attempt_id="attempt-1",
        manifest_sha256=bundle.manifest_sha256,
        manifest_schema_version=bundle.manifest.schema_version,
        package_version=bundle.manifest.package_version,
        promotion_timestamp=bundle.manifest.created_at,
        forced=False,
    )


def fake_destination_run():
    return DestinationRun(
        experiment_id="dst-exp",
        run_id="dst-run",
        attempt_id="attempt-1",
    )


def configure_ready_version(client, bundle, version_number):
    client.get_model_version.return_value = version(
        version_number,
        "READY",
        expected_version_tags(bundle),
    )
    client.get_model_version_download_uri.return_value = (
        f"dbfs:/registered/{version_number}"
    )


def corrupt_copy(bundle):
    copied = bundle.root.parent / "corrupt-registered-model"
    shutil.copytree(bundle.model_dir, copied)
    copied.joinpath("weights.bin").write_bytes(b"corrupt")
    return copied


def test_registration_polls_to_ready_and_verifies_artifact(
    bundle, request, destination_connection
):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version("7", "PENDING_REGISTRATION", {})
    client.get_model_version.side_effect = [
        version("7", "PENDING_REGISTRATION", {}),
        version("7", "READY", expected_version_tags(bundle)),
    ]
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    downloader = MagicMock(return_value=str(bundle.model_dir))
    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=request,
        connection=destination_connection,
        downloader=downloader,
        sleep=lambda delay: None,
    )
    assert result.model_version == "7"
    assert client.create_model_version.call_args.kwargs["source"] == "runs:/dst-run/model"
    assert client.create_model_version.call_args.kwargs["await_creation_for"] == 0


def test_timeout_contains_pending_identifiers(bundle, request, destination_connection):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version("7", "PENDING_REGISTRATION", {})
    client.get_model_version.return_value = version("7", "PENDING_REGISTRATION", {})
    clock = iter([0, request.registration_timeout_seconds + 1])
    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=request,
            connection=destination_connection,
            monotonic=lambda: next(clock),
            sleep=lambda delay: None,
        )
    assert raised.value.code is PromotionErrorCode.REGISTRATION_TIMEOUT
    assert raised.value.retryable is True
    assert raised.value.resources.destination_model_version == "7"
```

Add these lifecycle cases:

```python
def test_terminal_registration_failure_is_not_deleted(bundle, request, destination_connection):
    client = destination_connection.mlflow_client
    client.create_model_version.return_value = version("7", "FAILED_REGISTRATION", {})
    with pytest.raises(PromotionError) as raised:
        register_and_verify(
            bundle=bundle,
            destination_run=fake_destination_run(),
            request=request,
            connection=destination_connection,
        )
    assert raised.value.code is PromotionErrorCode.REGISTRATION_FAILED
    client.delete_model_version.assert_not_called()


def test_ready_version_repairs_mutable_metadata(bundle, request, destination_connection):
    client = destination_connection.mlflow_client
    client.get_model_version.side_effect = [
        version("7", "READY", {}, description=None),
        version("7", "READY", expected_version_tags(bundle)),
    ]
    client.get_model_version_download_uri.return_value = "dbfs:/registered/7"
    resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
    )
    assert client.set_model_version_tag.call_count == len(expected_version_tags(bundle))
    client.update_model_version.assert_called_once()


def test_conflicting_ready_run_is_rejected(bundle, request, destination_connection):
    conflicting = version("7", "READY", expected_version_tags(bundle))
    conflicting.run_id = "another-run"
    destination_connection.mlflow_client.get_model_version.return_value = conflicting
    with pytest.raises(PromotionError) as raised:
        verify_existing_ready_version(
            bundle=bundle,
            model_version="7",
            expected_run_id="expected-run",
            request=request,
            connection=destination_connection,
        )
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_registered_artifact_corruption_is_rejected(bundle, request, destination_connection):
    configure_ready_version(destination_connection.mlflow_client, bundle, version_number="7")
    with pytest.raises(PromotionError) as raised:
        resume_and_verify(
            bundle=bundle,
            model_version="7",
            expected_run_id="dst-run",
            request=request,
            connection=destination_connection,
            downloader=MagicMock(return_value=str(corrupt_copy(bundle))),
        )
    assert raised.value.code is PromotionErrorCode.CHECKSUM_MISMATCH


def test_resume_never_creates_another_version(bundle, request, destination_connection):
    configure_ready_version(destination_connection.mlflow_client, bundle, version_number="7")
    resume_and_verify(
        bundle=bundle,
        model_version="7",
        expected_run_id="dst-run",
        request=request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
    )
    destination_connection.mlflow_client.create_model_version.assert_not_called()


def test_ambiguous_create_reconciles_without_second_version(bundle, request, destination_connection):
    client = destination_connection.mlflow_client
    client.create_model_version.side_effect = requests.ConnectionError("response lost")
    client.search_model_versions.return_value = [
        version("7", "PENDING_REGISTRATION", expected_version_tags(bundle))
    ]
    client.get_model_version.return_value = version(
        "7", "READY", expected_version_tags(bundle)
    )
    result = register_and_verify(
        bundle=bundle,
        destination_run=fake_destination_run(),
        request=request,
        connection=destination_connection,
        downloader=MagicMock(return_value=str(bundle.model_dir)),
        sleep=lambda delay: None,
    )
    assert result.model_version == "7"
    client.create_model_version.assert_called_once()
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_registration.py -v
```

- [ ] **Step 3: Implement registration without raw REST**

```python
@dataclass(frozen=True)
class RegisteredDestination:
    model_name: str
    model_version: str
    run_id: str
```

Create exactly once:

```python
created = client.create_model_version(
    name=request.destination_model_name,
    source=f"runs:/{destination_run.run_id}/model",
    run_id=destination_run.run_id,
    tags=version_tags,
    description=bundle.manifest.metadata.get("model_version_description"),
    await_creation_for=0,
)
```

Poll public `get_model_version()` until `READY`, `FAILED_REGISTRATION`, or monotonic timeout. Never retry create blindly. A timeout is retryable and includes run/version IDs; terminal failure remains remote and raises `REGISTRATION_FAILED`.

If `create_model_version()` raises a transient or otherwise ambiguous transport exception, do not call it again. Reconcile with a safe exact-name `search_model_versions()` read and the promotion/attempt/run provenance tags: resume exactly one matching version, raise `DESTINATION_CONFLICT` for multiple matches, or raise a retryable `REGISTRATION_FAILED` containing the finished run ID when no created version is visible. A later top-level invocation performs the same reconciliation before considering any new create.

After READY, check the run ID, repair required mutable tags with `set_model_version_tag()`, repair description with `update_model_version()`, and re-read. Download `get_model_version_download_uri()` with the explicit destination tracking URI and verify exact manifest files. Resume functions must never call create.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_registration.py -v
git add src/model_artifact_promoter/registration.py tests/unit/test_registration.py
git commit -m "feat: register and verify destination versions"
```

---

### Task 9: Idempotency and Reconciliation

**Files:**
- Create: `src/model_artifact_promoter/reconcile.py`
- Create: `tests/unit/test_reconcile.py`

**Interfaces:**
- Consumes: destination client, experiment ID, destination model, promotion ID, force flag, and provenance tags.
- Produces: `ReconciliationAction`, `ReconciliationDecision`, and `decide_reconciliation(*, connection, destination_model_name, destination_experiment_id, promotion_id, force_new_version)`.

- [ ] **Step 1: Write failing state-table tests**

```python
from types import SimpleNamespace

import pytest

from model_artifact_promoter.errors import PromotionError, PromotionErrorCode
from model_artifact_promoter.provenance import (
    TAG_ATTEMPT_ID,
    TAG_MANIFEST_SCHEMA_VERSION,
    TAG_MANIFEST_SHA256,
    TAG_PACKAGE_VERSION,
    TAG_PROMOTION_ID,
    TAG_PROMOTION_TIMESTAMP,
    TAG_TRANSFER_STATE,
)
from model_artifact_promoter.reconcile import ReconciliationAction, decide_reconciliation
from tests.unit.fakes import mlflow_not_found_error


def identity_tags(
    *,
    manifest_sha256="a" * 64,
    manifest_schema_version="1",
    package_version="0.1.0",
    promotion_timestamp="2026-09-15T12:00:00+00:00",
):
    return {
        TAG_PROMOTION_ID: "promotion-1",
        TAG_ATTEMPT_ID: "attempt-1",
        TAG_MANIFEST_SHA256: manifest_sha256,
        TAG_MANIFEST_SCHEMA_VERSION: manifest_schema_version,
        TAG_PACKAGE_VERSION: package_version,
        TAG_PROMOTION_TIMESTAMP: promotion_timestamp,
    }


def matching_version(number, status, run_id, **identity):
    return SimpleNamespace(
        version=number,
        status=status,
        run_id=run_id,
        tags=identity_tags(**identity),
    )


def verified_run(run_id):
    tags = identity_tags()
    tags[TAG_TRANSFER_STATE] = "VERIFIED"
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FINISHED"),
        data=SimpleNamespace(tags=tags),
    )


def failed_run(run_id):
    tags = identity_tags()
    tags[TAG_TRANSFER_STATE] = "FAILED"
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FAILED"),
        data=SimpleNamespace(tags=tags),
    )


@pytest.mark.parametrize(
    ("status", "action"),
    [
        ("READY", ReconciliationAction.REUSE_READY),
        ("PENDING_REGISTRATION", ReconciliationAction.RESUME_PENDING),
        ("FAILED_REGISTRATION", ReconciliationAction.START_NEW),
    ],
)
def test_version_status_selects_action(destination_connection, status, action):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("7", status, run_id="run-7")
    ]
    destination_connection.mlflow_client.search_runs.return_value = []
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is action


def test_verified_run_without_version_resumes(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = []
    destination_connection.mlflow_client.search_runs.return_value = [verified_run("run-9")]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is ReconciliationAction.RESUME_RUN
    assert decision.run_id == "run-9"
```

Add these decision tests:

```python
def test_highest_ready_version_is_selected(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("2", "READY", "run-2"),
        matching_version("7", "READY", "run-7"),
    ]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.model_version == "7"


def test_multiple_pending_versions_are_a_conflict(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "PENDING_REGISTRATION", "run-6"),
        matching_version("7", "PENDING_REGISTRATION", "run-7"),
    ]
    with pytest.raises(PromotionError) as raised:
        decide_reconciliation(
            connection=destination_connection,
            destination_model_name="prod.ml.churn",
            destination_experiment_id="exp-1",
            promotion_id="promotion-1",
            force_new_version=False,
        )
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT


def test_failed_objects_are_reported_before_new_attempt(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("4", "FAILED_REGISTRATION", "run-4")
    ]
    destination_connection.mlflow_client.search_runs.return_value = [failed_run("run-4")]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is ReconciliationAction.START_NEW
    assert decision.prior_attempts[0].status == "FAILED_REGISTRATION"


def test_missing_destination_model_starts_new(destination_connection):
    destination_connection.mlflow_client.search_model_versions.side_effect = mlflow_not_found_error()
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=False,
    )
    assert decision.action is ReconciliationAction.START_NEW


def test_force_new_does_not_reuse_ready(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("7", "READY", "run-7")
    ]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=True,
    )
    assert decision.action is ReconciliationAction.START_NEW


def test_force_new_preserves_prior_manifest_identity(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version(
            "7",
            "READY",
            "run-7",
            manifest_sha256="a" * 64,
            manifest_schema_version="1",
            package_version="0.1.0",
            promotion_timestamp="2026-09-15T12:00:00+00:00",
        )
    ]
    decision = decide_reconciliation(
        connection=destination_connection,
        destination_model_name="prod.ml.churn",
        destination_experiment_id="exp-1",
        promotion_id="promotion-1",
        force_new_version=True,
    )
    assert decision.action is ReconciliationAction.START_NEW
    assert decision.manifest_sha256 == "a" * 64
    assert decision.manifest_created_at == "2026-09-15T12:00:00+00:00"


def test_conflicting_manifest_identities_are_rejected(destination_connection):
    destination_connection.mlflow_client.search_model_versions.return_value = [
        matching_version("6", "FAILED_REGISTRATION", "run-6", manifest_sha256="a" * 64),
        matching_version("7", "FAILED_REGISTRATION", "run-7", manifest_sha256="b" * 64),
    ]
    with pytest.raises(PromotionError) as raised:
        decide_reconciliation(
            connection=destination_connection,
            destination_model_name="prod.ml.churn",
            destination_experiment_id="exp-1",
            promotion_id="promotion-1",
            force_new_version=False,
        )
    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_reconcile.py -v
```

- [ ] **Step 3: Implement decisions**

```python
from dataclasses import dataclass
from enum import Enum


class ReconciliationAction(str, Enum):
    START_NEW = "START_NEW"
    REUSE_READY = "REUSE_READY"
    RESUME_PENDING = "RESUME_PENDING"
    RESUME_RUN = "RESUME_RUN"


@dataclass(frozen=True)
class ReconciliationDecision:
    action: ReconciliationAction
    run_id: str | None = None
    model_version: str | None = None
    attempt_id: str | None = None
    manifest_sha256: str | None = None
    manifest_schema_version: int | None = None
    manifest_package_version: str | None = None
    manifest_created_at: str | None = None
    prior_attempts: tuple[PriorAttempt, ...] = ()
```

Search destination versions by exact model-name filter, then inspect promotion tags in Python. Prefer the highest numeric READY version. If no READY exists, resume exactly one pending version; multiple pending versions raise `DESTINATION_CONFLICT`. Search the one destination experiment for promotion-tagged runs. A verified run without a version yields `RESUME_RUN`; failed/incomplete objects become prior-attempt records. Best-effort mark incomplete RUNNING transfers FAILED before `START_NEW`. Force-new always starts a new attempt after collecting diagnostics. Never delete.

For every matching run/version, read and validate the manifest SHA-256, schema version, package version, and promotion timestamp tags. All objects for one promotion ID must agree on this stable manifest identity; incomplete or conflicting identity tags raise `DESTINATION_CONFLICT` instead of allowing a blind duplicate. Return that identity even with `START_NEW` so retries after a failed attempt and deliberate forced versions rebuild or reuse the same manifest. Return `None` for all four fields only when no prior remote attempt exists.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/python -m pytest tests/unit/test_reconcile.py -v
git add src/model_artifact_promoter/reconcile.py tests/unit/test_reconcile.py
git commit -m "feat: reconcile prior promotion attempts"
```

---

### Task 10: Top-Level Promotion Orchestrator

**Files:**
- Create: `src/model_artifact_promoter/promotion.py`
- Create: `tests/unit/test_promotion.py`
- Modify: `src/model_artifact_promoter/__init__.py`

**Interfaces:**
- Consumes: Tasks 1-9.
- Produces: `promote_model_version(request, source, destination) -> PromotionResult`.

- [ ] **Step 1: Write failing orchestration tests**

Use monkeypatches at component boundaries. Create `tests/unit/test_promotion.py` with this shared runtime and the branch/lifecycle tests below:

```python
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import model_artifact_promoter.promotion as promotion_module
from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode, PromotionPhase
from model_artifact_promoter.models import PriorAttempt, PromotionDisposition
from model_artifact_promoter.preflight import PreflightContext, WorkspaceIdentity
from model_artifact_promoter.promotion import promote_model_version
from model_artifact_promoter.reconcile import (
    ReconciliationAction,
    ReconciliationDecision,
)
from model_artifact_promoter.registration import RegisteredDestination
from model_artifact_promoter.source import ResolvedSource


@dataclass
class RuntimeFakes:
    bundle: object
    source_reference: object
    selected_metadata: object
    decision: ReconciliationDecision = field(
        default_factory=lambda: ReconciliationDecision(
            action=ReconciliationAction.START_NEW
        )
    )
    calls: list[str] = field(default_factory=list)
    created_run_count: int = 0
    created_version_count: int = 0
    create_bundle_kwargs: dict = field(default_factory=dict)
    last_bundle_root: Path | None = None
    raise_from_bundle: Exception | None = None

    @property
    def implicit_directory_exists_after_return(self):
        return self.last_bundle_root is not None and self.last_bundle_root.exists()

    def with_manifest_identity(self, action, *, run_id=None, model_version=None):
        return ReconciliationDecision(
            action=action,
            run_id=run_id,
            model_version=model_version,
            attempt_id="attempt-1",
            manifest_sha256=self.bundle.manifest_sha256,
            manifest_schema_version=self.bundle.manifest.schema_version,
            manifest_package_version=self.bundle.manifest.package_version,
            manifest_created_at=self.bundle.manifest.created_at,
        )

    def install(self, monkeypatch):
        source_identity = WorkspaceIdentity(11, "https://source.example")
        destination_identity = WorkspaceIdentity(22, "https://destination.example")
        preflight = PreflightContext(
            source_identity=source_identity,
            destination_identity=destination_identity,
            destination_catalog="prod",
            destination_schema="ml",
            destination_experiment_id="dst-exp",
        )
        resolved = ResolvedSource(
            reference=self.source_reference,
            artifact_uri="dbfs:/source/model",
            metadata=self.selected_metadata,
        )

        monkeypatch.setattr(promotion_module, "run_preflight", lambda *args: preflight)
        monkeypatch.setattr(promotion_module, "resolve_source", lambda *args: resolved)
        monkeypatch.setattr(
            promotion_module,
            "compute_promotion_id",
            lambda *args: self.bundle.manifest.promotion_id,
        )
        monkeypatch.setattr(
            promotion_module,
            "decide_reconciliation",
            lambda **kwargs: self.decision,
        )
        monkeypatch.setattr(
            promotion_module,
            "download_source_artifact",
            lambda *args, **kwargs: self.bundle.model_dir,
        )

        def fake_create_bundle(**kwargs):
            if self.raise_from_bundle is not None:
                raise self.raise_from_bundle
            self.create_bundle_kwargs = kwargs
            root = Path(kwargs["bundle_root"])
            model_dir = root / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            self.last_bundle_root = root
            return dataclasses.replace(self.bundle, root=root, model_dir=model_dir)

        monkeypatch.setattr(promotion_module, "create_bundle", fake_create_bundle)
        monkeypatch.setattr(
            promotion_module,
            "installed_package_version",
            lambda: self.bundle.manifest.package_version,
        )

        def fake_write(**kwargs):
            self.calls.append("write_destination_run")
            self.created_run_count += 1
            return DestinationRun("dst-exp", "dst-run", "attempt-1")

        def fake_verify_run(**kwargs):
            self.calls.append("verify_destination_run")
            return DestinationRun("dst-exp", "dst-run", "attempt-1")

        def fake_register(**kwargs):
            self.calls.append("register_and_verify")
            self.created_version_count += 1
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        def fake_resume(**kwargs):
            self.calls.append("resume_and_verify")
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        def fake_reuse(**kwargs):
            self.calls.append("verify_existing_ready_version")
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        monkeypatch.setattr(promotion_module, "write_destination_run", fake_write)
        monkeypatch.setattr(promotion_module, "verify_destination_run", fake_verify_run)
        monkeypatch.setattr(promotion_module, "ensure_registered_model", lambda **kwargs: None)
        monkeypatch.setattr(promotion_module, "register_and_verify", fake_register)
        monkeypatch.setattr(promotion_module, "resume_and_verify", fake_resume)
        monkeypatch.setattr(promotion_module, "verify_existing_ready_version", fake_reuse)


@pytest.fixture
def runtime_fakes(bundle, source_reference, selected_metadata):
    return RuntimeFakes(bundle, source_reference, selected_metadata)


def test_new_promotion_creates_one_run_and_version(
    monkeypatch, request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(
        request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.disposition is PromotionDisposition.CREATED
    assert runtime_fakes.created_run_count == 1
    assert runtime_fakes.created_version_count == 1


def test_ready_promotion_is_verified_and_reused(
    monkeypatch, request, connections, runtime_fakes
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        ReconciliationAction.REUSE_READY,
        run_id="dst-run",
        model_version="7",
    )
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(
        request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.disposition is PromotionDisposition.REUSED
    assert runtime_fakes.created_run_count == 0
    assert runtime_fakes.created_version_count == 0
    assert "verify_existing_ready_version" in runtime_fakes.calls


@pytest.mark.parametrize(
    ("action", "required_call", "created_versions"),
    [
        (ReconciliationAction.RESUME_PENDING, "resume_and_verify", 0),
        (ReconciliationAction.RESUME_RUN, "verify_destination_run", 1),
    ],
)
def test_resume_branches(monkeypatch, request, connections, runtime_fakes, action, required_call, created_versions):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        action,
        run_id="dst-run",
        model_version="7" if action is ReconciliationAction.RESUME_PENDING else None,
    )
    runtime_fakes.install(monkeypatch)
    promote_model_version(request, source=connections.source, destination=connections.destination)
    assert required_call in runtime_fakes.calls
    assert runtime_fakes.created_version_count == created_versions


def test_configured_transfer_directory_is_retained(monkeypatch, request, connections, runtime_fakes, tmp_path):
    runtime_fakes.install(monkeypatch)
    configured = dataclasses.replace(request, transfer_dir=tmp_path)
    result = promote_model_version(configured, source=connections.source, destination=connections.destination)
    assert result.transfer_dir.parent == tmp_path
    assert result.transfer_dir.exists()


def test_implicit_temporary_directory_is_removed(monkeypatch, request, connections, runtime_fakes):
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(request, source=connections.source, destination=connections.destination)
    assert result.transfer_dir is None
    assert runtime_fakes.implicit_directory_exists_after_return is False


def test_prior_attempts_are_returned(monkeypatch, request, connections, runtime_fakes):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.decision,
        prior_attempts=(PriorAttempt("old", "old-run", "3", "FAILED_REGISTRATION"),),
    )
    result = promote_model_version(request, source=connections.source, destination=connections.destination)
    assert result.prior_attempts[0].run_id == "old-run"


def test_retry_reuses_remote_manifest_identity(monkeypatch, request, connections, runtime_fakes):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.decision,
        manifest_sha256=runtime_fakes.bundle.manifest_sha256,
        manifest_schema_version=runtime_fakes.bundle.manifest.schema_version,
        manifest_package_version=runtime_fakes.bundle.manifest.package_version,
        manifest_created_at=runtime_fakes.bundle.manifest.created_at,
    )
    runtime_fakes.install(monkeypatch)
    promote_model_version(request, source=connections.source, destination=connections.destination)
    assert runtime_fakes.create_bundle_kwargs["package_version"] == runtime_fakes.bundle.manifest.package_version
    assert runtime_fakes.create_bundle_kwargs["created_at"] == runtime_fakes.bundle.manifest.created_at


def test_structured_error_is_preserved(monkeypatch, request, connections, runtime_fakes):
    runtime_fakes.install(monkeypatch)
    expected = PromotionError(
        code=PromotionErrorCode.CHECKSUM_MISMATCH,
        phase=PromotionPhase.VERIFICATION,
        message="mismatch",
        retryable=False,
    )
    runtime_fakes.raise_from_bundle = expected
    with pytest.raises(PromotionError) as raised:
        promote_model_version(request, source=connections.source, destination=connections.destination)
    assert raised.value is expected


def test_unexpected_error_is_wrapped(monkeypatch, request, connections, runtime_fakes):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.raise_from_bundle = RuntimeError("unexpected")
    with pytest.raises(PromotionError) as raised:
        promote_model_version(request, source=connections.source, destination=connections.destination)
    assert raised.value.code is PromotionErrorCode.UNEXPECTED_ERROR
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_logs_never_include_exception_credentials(
    monkeypatch, request, connections, runtime_fakes, caplog
):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.raise_from_bundle = RuntimeError("client_secret=do-not-log")
    with pytest.raises(PromotionError):
        promote_model_version(request, source=connections.source, destination=connections.destination)
    assert "do-not-log" not in caplog.text
```

- [ ] **Step 2: Run and confirm the module is missing**

```bash
.venv/bin/python -m pytest tests/unit/test_promotion.py -v
```

- [ ] **Step 3: Implement the synchronous state machine**

Use exactly:

```python
def promote_model_version(
    request: PromotionRequest,
    source: WorkspaceConnection,
    destination: WorkspaceConnection,
) -> PromotionResult:
```

Sequence:

1. Run preflight and resolve source.
2. Compute the promotion ID.
3. Decide reconciliation before creating a new wall-clock-dependent manifest.
4. Allocate configured `<transfer_dir>/<promotion_id>` or an implicit `TemporaryDirectory`; keep source downloads in a separate staging subdirectory, never inside an existing bundle.
5. If a retained bundle exists, load and verify it. Otherwise download the source and build the bundle. Require any reconciliation schema to equal supported `MANIFEST_SCHEMA_VERSION = 1`, and reuse the recorded package version and creation timestamp when present; use `installed_package_version()` and the current UTC time only for the first attempt.
6. When reconciliation supplied a prior manifest SHA-256, require the rebuilt or retained bundle to match it before any destination mutation. Treat a mismatch as `DESTINATION_CONFLICT` because the source artifact or selected metadata changed for an existing promotion ID.
7. READY: verify existing and return REUSED.
8. PENDING: resume polling/verification and return REUSED.
9. Verified run: reverify run, ensure model, register, return CREATED.
10. New: generate UUID attempt ID, write one run, ensure model, register, return CREATED.
11. Populate result references, manifest checksum, retained path, and prior attempts.
12. Delete only implicit local temporary data in `finally`.

Re-raise existing `PromotionError`; wrap other exceptions as `UNEXPECTED_ERROR` with known partial resources and chained cause.

Use the standard `logging` module to emit phase transitions and promotion, attempt, run, and version IDs. Failure logs contain only structured error code, phase, and retryable flag; do not interpolate exception text, client objects, headers, model contents, or credentials, and do not pass `exc_info=True`.

Export the public surface:

```python
from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.errors import PromotionError, PromotionErrorCode, PromotionPhase
from model_artifact_promoter.models import (
    MetadataSelection,
    PromotionDisposition,
    PromotionRequest,
    PromotionResult,
)
from model_artifact_promoter.promotion import promote_model_version

__all__ = [
    "MetadataSelection",
    "PromotionDisposition",
    "PromotionError",
    "PromotionErrorCode",
    "PromotionPhase",
    "PromotionRequest",
    "PromotionResult",
    "WorkspaceConnection",
    "promote_model_version",
]
```

- [ ] **Step 4: Run all unit tests and commit**

```bash
.venv/bin/python -m pytest tests/unit -v
git add src/model_artifact_promoter/promotion.py src/model_artifact_promoter/__init__.py tests/unit/test_promotion.py
git commit -m "feat: orchestrate targeted model promotion"
```

---

### Task 11: Opt-In Databricks Integration Coverage

**Files:**
- Create: `tests/integration/conftest.py`
- Create: `tests/integration/test_databricks_promotion.py`
- Create: `tests/integration/test_service_principal.py`
- Create: `tests/integration/write_test_profiles.py`
- Create: `tests/integration/README.md`
- Create: `tests/unit/test_write_test_profiles.py`

**Interfaces:**
- Consumes: Task 10 public API and explicit environment configuration.
- Produces: live two-workspace tests using unique resources.

- [ ] **Step 1: Add configuration that never chooses profiles**

Require exactly:

```python
REQUIRED_ENV = (
    "MAP_SOURCE_PROFILE",
    "MAP_DESTINATION_PROFILE",
    "MAP_SOURCE_NAMESPACE",
    "MAP_DESTINATION_NAMESPACE",
    "MAP_DESTINATION_EXPERIMENT_ROOT",
)
```

Implement the environment gate and explicit connections as follows:

```python
def require_environment(names):
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        pytest.skip("missing explicit integration variables: " + ", ".join(missing))
    return {name: os.environ[name].strip() for name in names}


@pytest.fixture(scope="session")
def live_config():
    values = require_environment(REQUIRED_ENV)
    for name in ("MAP_SOURCE_NAMESPACE", "MAP_DESTINATION_NAMESPACE"):
        if len(values[name].split(".")) != 2:
            pytest.fail(f"{name} must be catalog.schema")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + uuid4().hex[:8]
    return LiveConfig.from_values(values, suffix=suffix)


@pytest.fixture(scope="session")
def live_connections(live_config):
    return LiveConnections(
        source=WorkspaceConnection.from_profile(live_config.source_profile),
        destination=WorkspaceConnection.from_profile(live_config.destination_profile),
    )
```

Maintain an `OwnedResources` fixture containing exact source/destination model names, experiment IDs, run IDs, and model versions created by the session. Its finalizer compares each candidate against that exact recorded set and validates the generated final name component contains the session suffix before calling public deletion methods; it never discovers deletion targets with a wildcard. `MAP_KEEP_TEST_RESOURCES=1` prints the non-secret resource identifiers and returns without deletion.

For CI only, implement `write_test_profiles.py` with this credential-safe core:

```python
def profile_values(side, auth):
    prefix = f"MAP_{side.upper()}_"
    names = [prefix + "HOST"]
    names += [prefix + "TOKEN"] if auth == "token" else [prefix + "CLIENT_ID", prefix + "CLIENT_SECRET"]
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    values = {"host": os.environ[prefix + "HOST"].strip()}
    if auth == "token":
        values["token"] = os.environ[prefix + "TOKEN"].strip()
    else:
        values.update(
            auth_type="oauth-m2m",
            client_id=os.environ[prefix + "CLIENT_ID"].strip(),
            client_secret=os.environ[prefix + "CLIENT_SECRET"].strip(),
        )
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth", choices=("token", "oauth-m2m"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = configparser.RawConfigParser()
    config["source-test"] = profile_values("source", args.auth)
    config["destination-test"] = profile_values("destination", args.auth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        config.write(handle)
    args.output.chmod(0o600)
```

The script calls `main()` under the normal `if __name__ == "__main__"` guard and never prints configuration values. Unit-test token and OAuth M2M output with temporary fake values, assert mode `0600`, and assert a missing-variable error names only the missing key.

- [ ] **Step 2: Write the main live promotion test**

Create the source fixture entirely through public APIs:

```python
from mlflow.models import infer_signature


def create_source_model(config, connection, tmp_path):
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
    experiment_id = ensure_test_experiment(connection, config.source_experiment_name)
    run = connection.mlflow_client.create_run(
        experiment_id,
        run_name=f"map-source-{config.suffix}",
        tags={"team": "promotion-test"},
    )
    connection.mlflow_client.log_param(run.info.run_id, "max_depth", "not-applicable")
    connection.mlflow_client.log_metric(run.info.run_id, "validation_accuracy", 0.75, timestamp=1000, step=0)
    connection.mlflow_client.log_metric(run.info.run_id, "validation_accuracy", 1.0, timestamp=2000, step=1)
    connection.mlflow_client.log_artifacts(run.info.run_id, str(model_dir), artifact_path="model")
    connection.mlflow_client.set_terminated(run.info.run_id, status="FINISHED")
    connection.mlflow_client.create_registered_model(config.source_model_name, description="Integration model")
    version = connection.mlflow_client.create_model_version(
        name=config.source_model_name,
        source=f"runs:/{run.info.run_id}/model",
        run_id=run.info.run_id,
        tags={"change_ticket": "TEST-1"},
        description="Integration candidate",
    )
    return model, run.info.run_id, str(version.version)
```

Promote and assert idempotency:

```python
created = promote_model_version(request, source=source_connection, destination=destination_connection)
reused = promote_model_version(request, source=source_connection, destination=destination_connection)
forced = promote_model_version(
    dataclasses.replace(request, force_new_version=True),
    source=source_connection,
    destination=destination_connection,
)

assert created.disposition is PromotionDisposition.CREATED
assert reused.disposition is PromotionDisposition.REUSED
assert reused.destination.model_version == created.destination.model_version
assert forced.destination.model_version != created.destination.model_version
```

Assert parameter, two-point metric history, run tag, version tag, provenance, exact checksums, READY status, and destination predictions equal source predictions after public download and local `mlflow.pyfunc.load_model()`.

- [ ] **Step 3: Add append, namespace-failure, and service-principal tests**

Pre-create a destination model and assert append does not alter its description. Use an absent schema and assert namespace failure before destination run creation.

```python
def test_appends_without_overwriting_existing_model(live_fixture):
    live_fixture.destination_client.create_registered_model(
        live_fixture.destination_model_name,
        description="Destination-owned description",
    )
    result = live_fixture.promote()
    assert result.destination.model_version == "1"
    registered = live_fixture.destination_client.get_registered_model(
        live_fixture.destination_model_name
    )
    assert registered.description == "Destination-owned description"


def test_missing_schema_fails_before_run_creation(live_fixture):
    request = dataclasses.replace(
        live_fixture.request,
        destination_model_name=f"{live_fixture.destination_catalog}.absent_{live_fixture.suffix}.model",
    )
    before = list_test_runs(live_fixture.destination_client, live_fixture.suffix)
    with pytest.raises(PromotionError) as raised:
        promote_model_version(request, live_fixture.source, live_fixture.destination)
    assert raised.value.code is PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND
    assert list_test_runs(live_fixture.destination_client, live_fixture.suffix) == before
```

For service principals require separate explicit variables:

```text
MAP_SP_SOURCE_PROFILE
MAP_SP_DESTINATION_PROFILE
MAP_SP_SOURCE_NAMESPACE
MAP_SP_DESTINATION_NAMESPACE
MAP_SP_DESTINATION_EXPERIMENT_ROOT
```

Mark with both `databricks` and `service_principal`, perform one essential promotion, and treat successful READY verification as authentication proof without inspecting secrets.

```python
@pytest.mark.databricks
@pytest.mark.service_principal
def test_service_principal_promotes_ready_version(sp_live_fixture):
    result = sp_live_fixture.promote(metadata=MetadataSelection.essential())
    version = sp_live_fixture.destination.mlflow_client.get_model_version(
        result.destination.model_name,
        result.destination.model_version,
    )
    assert version.status == "READY"
```

- [ ] **Step 4: Document and verify collection**

Document:

```bash
.venv/bin/python -m pytest tests/integration --collect-only -q

MAP_SOURCE_PROFILE=source-profile \
MAP_DESTINATION_PROFILE=destination-profile \
MAP_SOURCE_NAMESPACE=dev_catalog.ml \
MAP_DESTINATION_NAMESPACE=prod_catalog.ml \
MAP_DESTINATION_EXPERIMENT_ROOT=/Users/team/model-promotions \
.venv/bin/python -m pytest tests/integration/test_databricks_promotion.py -m databricks -v
```

Run collection without variables. Expected: collection succeeds and execution would skip clearly; no profile is inferred.

- [ ] **Step 5: Run one operator-approved live test and commit**

Have the operator explicitly choose both profiles/namespaces. Expected: source and destination reach READY, prediction/checksum checks pass, and cleanup touches only unique test resources.

```bash
git add tests/integration tests/unit/test_write_test_profiles.py
git commit -m "test: add live promotion smoke coverage"
```

---

### Task 12: User Documentation, CI, and Wheel Smoke Test

**Files:**
- Modify: `README.md`
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/databricks-smoke.yml`
- Create: `.github/dependabot.yml`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: final API and test commands.
- Produces: customer docs, supported-version CI, and explicit live workflows.

- [ ] **Step 1: Write installation and workflow documentation**

Document wheel use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install model_artifact_promoter-0.1.0-py3-none-any.whl
```

Document contributor setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

Include complete profile and injected-client examples, named OAuth M2M service-principal setup without secrets, no implicit DEFAULT, CREATED/REUSED behavior, `PromotionError.to_dict()`, transfer retention, and every non-goal.

Document semantic versioning for public data classes/error codes and independent integer versioning for `manifest.json`. State that future unsupported manifest versions fail explicitly instead of being guessed or silently upgraded.

- [ ] **Step 2: Add CI**

`.github/workflows/ci.yml` must include:

- Python 3.10/3.11/3.12 unit matrix.
- Lower-bound job installing `mlflow==3.1.*` and `databricks-sdk==0.60.*`.
- Latest-compatible job using declared bounds.
- Build job running `python -m build`.
- Clean temporary venv installing the wheel and running:

```bash
python -c "from model_artifact_promoter import PromotionRequest, WorkspaceConnection, promote_model_version; print(PromotionRequest.__name__)"
```

Use current major checkout/setup-python actions, pip cache, and `contents: read`. No Databricks credentials belong in this workflow.

Use this matrix shape:

```yaml
name: CI
on:
  pull_request:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  unit:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip
      - run: python -m pip install -e ".[test]"
      - run: python -m pytest tests/unit -v
```

Add these exact dependency/package commands as sibling jobs, each with checkout and Python 3.12 setup first:

```yaml
  lower-bounds:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: python -m pip install -e ".[test]"
      - run: python -m pip install "mlflow==3.1.*" "databricks-sdk==0.60.*"
      - run: python -m pytest tests/unit -v
  latest-compatible:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: python -m pip install -U -e ".[test]"
      - run: python -m pytest tests/unit -v
  package-smoke:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: python -m pip install "build>=1.2,<2"
      - run: python -m build
      - run: python -m venv /tmp/wheel-smoke
      - run: /tmp/wheel-smoke/bin/python -m pip install dist/model_artifact_promoter-0.1.0-py3-none-any.whl
      - run: /tmp/wheel-smoke/bin/python -c "from model_artifact_promoter import PromotionRequest, WorkspaceConnection, promote_model_version; print(PromotionRequest.__name__)"
```

- [ ] **Step 3: Add explicit live workflow**

Use `workflow_dispatch` only. Map environment secrets to the five MAP variables and run the standard live module. Add an optional service-principal job for the five MAP_SP variables. Fail before pytest if any required secret is empty. Add concurrency so tests cannot share namespaces simultaneously.

The standard live job must follow this shape; duplicate it for the SP variables and SP test module:

```yaml
name: Databricks smoke
on:
  workflow_dispatch:
concurrency:
  group: model-artifact-promoter-smoke
  cancel-in-progress: false
permissions:
  contents: read
jobs:
  user-auth-smoke:
    runs-on: ubuntu-latest
    environment: databricks-smoke
    env:
      DATABRICKS_CONFIG_FILE: ${{ runner.temp }}/databrickscfg
      MAP_SOURCE_PROFILE: source-test
      MAP_DESTINATION_PROFILE: destination-test
      MAP_SOURCE_HOST: ${{ secrets.MAP_SOURCE_HOST }}
      MAP_SOURCE_TOKEN: ${{ secrets.MAP_SOURCE_TOKEN }}
      MAP_DESTINATION_HOST: ${{ secrets.MAP_DESTINATION_HOST }}
      MAP_DESTINATION_TOKEN: ${{ secrets.MAP_DESTINATION_TOKEN }}
      MAP_SOURCE_NAMESPACE: ${{ secrets.MAP_SOURCE_NAMESPACE }}
      MAP_DESTINATION_NAMESPACE: ${{ secrets.MAP_DESTINATION_NAMESPACE }}
      MAP_DESTINATION_EXPERIMENT_ROOT: ${{ secrets.MAP_DESTINATION_EXPERIMENT_ROOT }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install -e ".[test]"
      - name: Validate explicit configuration
        run: |
          test -n "$MAP_SOURCE_HOST"
          test -n "$MAP_SOURCE_TOKEN"
          test -n "$MAP_DESTINATION_HOST"
          test -n "$MAP_DESTINATION_TOKEN"
          test -n "$MAP_SOURCE_NAMESPACE"
          test -n "$MAP_DESTINATION_NAMESPACE"
          test -n "$MAP_DESTINATION_EXPERIMENT_ROOT"
      - run: python tests/integration/write_test_profiles.py --auth token --output "$DATABRICKS_CONFIG_FILE"
      - run: python -m pytest tests/integration/test_databricks_promotion.py -m databricks -v
```

The SP job sets `MAP_SP_SOURCE_PROFILE=source-test` and `MAP_SP_DESTINATION_PROFILE=destination-test`, maps the `MAP_SP_*` host/client-ID/client-secret secrets into the `MAP_SOURCE_*` and `MAP_DESTINATION_*` names consumed by `write_test_profiles.py --auth oauth-m2m`, and runs only `test_service_principal.py`. GitHub masks the environment secrets, and the script never prints their values.

Create `.github/dependabot.yml` with monthly `pip` updates rooted at `/` and monthly `github-actions` updates rooted at `/`. Set an open-pull-request limit of five for each ecosystem; CI and the manually approved live smoke workflow remain the merge gates.

```yaml
version: 2
updates:
  - package-ecosystem: pip
    directory: /
    schedule:
      interval: monthly
    open-pull-requests-limit: 5
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: monthly
    open-pull-requests-limit: 5
```

- [ ] **Step 4: Run release checks**

```bash
.venv/bin/python -m pytest tests/unit -v
.venv/bin/python -m pytest tests/integration --collect-only -q
.venv/bin/python -m build
python3 -m venv /private/tmp/model-artifact-promoter-wheel-smoke
/private/tmp/model-artifact-promoter-wheel-smoke/bin/python -m pip install dist/model_artifact_promoter-0.1.0-py3-none-any.whl
/private/tmp/model-artifact-promoter-wheel-smoke/bin/python -c "from model_artifact_promoter import PromotionRequest, WorkspaceConnection, promote_model_version; print(PromotionRequest.__name__)"
```

Expected: unit tests pass, integration tests collect, distributions build, and clean import prints `PromotionRequest`.

- [ ] **Step 5: Verify forbidden dependencies and commit**

```bash
rg -n "mlflow_export_import|_tracking_client|_registry_client|api_client\.do|/api/2\.0/mlflow" src tests README.md pyproject.toml
```

Expected: no matches.

```bash
git add README.md pyproject.toml .github/workflows/ci.yml .github/workflows/databricks-smoke.yml .github/dependabot.yml
git commit -m "docs: add promoter usage and release checks"
```

---

## Final Acceptance Run

```bash
.venv/bin/python -m pytest tests/unit -v
.venv/bin/python -m pytest tests/integration --collect-only -q
.venv/bin/python -m build
git status --short
```

Expected: unit tests pass, integration tests collect without implicit authentication, distributions build, and working tree is clean. Run the explicitly configured user-OAuth and service-principal smoke workflows before publishing version `0.1.0`.
