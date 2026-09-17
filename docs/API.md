# Python API Reference

`model-artifact-promoter` provides a synchronous Python API for promoting one
exact MLflow Unity Catalog model version between two explicitly authenticated
Databricks workspaces.

For installation, authentication setup, operational behavior, and package
scope, see the [project README](../README.md).

## Supported public imports

Import supported API objects from the package root:

```python
from model_artifact_promoter import (
    MetadataSelection,
    PromotionDisposition,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
    PromotionRequest,
    PromotionResult,
    WorkspaceConnection,
    promote_model_version,
)
```

Objects and functions in internal modules are implementation details unless
they are exported above.

## Quick start

```python
from model_artifact_promoter import (
    MetadataSelection,
    PromotionRequest,
    WorkspaceConnection,
    promote_model_version,
)

request = PromotionRequest(
    source_model_name="dev_catalog.ml.customer_churn",
    source_model_version=5,
    destination_model_name="prod_catalog.ml.customer_churn",
    destination_experiment_name="/Shared/promotions/customer_churn",
    expected_source_run_id="3d7833d8c9c84237b51c44c144c3e528",
    metadata=MetadataSelection.essential(),
)

result = promote_model_version(
    request,
    source=WorkspaceConnection.from_profile("source-sp"),
    destination=WorkspaceConnection.from_profile("destination-sp"),
)

print(result.disposition.value)
print(result.destination.run_id)
print(result.destination.model_version)
```

The destination catalog and schema must already exist. The destination
experiment and registered model are created when absent.

## `promote_model_version`

```python
def promote_model_version(
    request: PromotionRequest,
    source: WorkspaceConnection,
    destination: WorkspaceConnection,
) -> PromotionResult
```

Promotes the model version selected by `request` and returns only after the
destination run, registered-model version, artifact checksums, and provenance
have been verified.

The operation is idempotent by default. Repeating an equivalent request
reconciles and verifies the earlier completed promotion instead of creating a
duplicate model version. Set `force_new_version=True` on the request only when
another destination version is intentional.

The function raises `PromotionError` for operational failures. Invalid request
or connection construction can raise `ValueError` before promotion starts.

## `WorkspaceConnection`

```python
@dataclass(frozen=True)
class WorkspaceConnection:
    mlflow_client: MlflowClient
    workspace_client: WorkspaceClient
    profile: str | None = None
```

A connection contains aligned MLflow and Databricks SDK clients for one
workspace. Construct source and destination connections separately.

### `WorkspaceConnection.from_profile`

```python
@classmethod
def from_profile(cls, profile: str) -> WorkspaceConnection
```

Creates both clients from an explicit named Databricks profile. Blank profile
names are rejected, and the package never silently selects `DEFAULT`.

The named profile can use any supported Databricks unified-authentication mode,
including user OAuth, PAT authentication, and OAuth M2M for a service
principal.

```python
source = WorkspaceConnection.from_profile("source-user")
destination = WorkspaceConnection.from_profile("destination-sp")
```

### `WorkspaceConnection.from_clients`

```python
@classmethod
def from_clients(
    cls,
    mlflow_client: MlflowClient,
    workspace_client: WorkspaceClient,
) -> WorkspaceConnection
```

Accepts caller-managed clients. The caller owns authentication, credential
lifetime, source/destination alignment, and Unity Catalog registry
configuration. Detectable HTTP host mismatches are rejected.

```python
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from model_artifact_promoter import WorkspaceConnection

profile = "destination-sp"
connection = WorkspaceConnection.from_clients(
    mlflow_client=MlflowClient(
        tracking_uri=f"databricks://{profile}",
        registry_uri=f"databricks-uc://{profile}",
    ),
    workspace_client=WorkspaceClient(profile=profile),
)
```

The injected MLflow client must expose a tracking URI that remains resolvable
for public MLflow artifact downloads. Client construction does not mutate
MLflow's process-global tracking or registry URI.

## `PromotionRequest`

```python
@dataclass(frozen=True)
class PromotionRequest:
    source_model_name: str
    source_model_version: str | int
    destination_model_name: str
    destination_experiment_name: str
    expected_source_run_id: str | None = None
    metadata: MetadataSelection = MetadataSelection.essential()
    transfer_dir: Path | None = None
    registration_timeout_seconds: float = 600
    force_new_version: bool = False
```

| Field | Required | Description |
|---|---:|---|
| `source_model_name` | Yes | Fully qualified Unity Catalog name in `catalog.schema.model` form. |
| `source_model_version` | Yes | Positive integer or its string representation. Stored as a string after validation. |
| `destination_model_name` | Yes | Fully qualified Unity Catalog destination name. |
| `destination_experiment_name` | Yes | Absolute MLflow experiment path. A `/Workspace/...` input is normalized to `/...`. |
| `expected_source_run_id` | No | Safety guard. Promotion fails if the source version resolves to another run ID. A supplied value cannot be blank. |
| `metadata` | No | Metadata-copy policy. Defaults to `MetadataSelection.essential()`. |
| `transfer_dir` | No | Parent directory for a retained, verified transfer bundle. A promotion-ID subdirectory is created below it. |
| `registration_timeout_seconds` | No | Finite positive registration wait in seconds. Defaults to `600`. |
| `force_new_version` | No | When `True`, intentionally creates a new destination attempt/version instead of reusing an equivalent completed promotion. |

When `transfer_dir` is omitted, the temporary bundle is removed after the
call. When it is supplied, protect the retained bundle as customer data because
its manifest can contain selected metadata. Credentials are never stored in
the bundle.

## `MetadataSelection`

Controls which metadata accompanies the model artifact.

### Essential metadata

```python
metadata = MetadataSelection.essential()
```

Copies required promotion provenance and model descriptions without copying
user-defined parameters, metrics, or tags.

### Allowlisted metadata

```python
metadata = MetadataSelection.allowlisted(
    parameter_keys=("training_dataset",),
    metric_keys=("accuracy", "f1_score"),
    run_tag_keys=("team",),
    model_version_tag_keys=("validation_status",),
)
```

Each argument is a tuple of exact key names. Empty keys, patterns, wildcards,
and regular expressions are unsupported.

### All user-defined metadata

```python
metadata = MetadataSelection.all_user_defined()
```

Explicitly opts in to copying all user-defined parameters, complete metric
histories, run tags, and model-version tags.

Protected `mlflow.`, `databricks.`, and `model_artifact_promoter.` tags are
never copied. Model aliases and stages are not copied. The internal
`model_artifact_promoter.registration_create_owner` run parameter is also
excluded.

## `PromotionResult`

```python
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

| Field | Description |
|---|---|
| `disposition` | `CREATED` when this call created the version, or `REUSED` when it reconciled an equivalent prior promotion. |
| `source` | Resolved source workspace ID, host, model name, version, and run ID. |
| `destination` | Verified destination model name, model version, run ID, and experiment ID. |
| `promotion_id` | Stable identity computed for this source and destination promotion. |
| `manifest_sha256` | SHA-256 digest of the verified transfer manifest. |
| `transfer_dir` | Retained promotion bundle path, or `None` when temporary storage was used. |
| `prior_attempts` | Earlier destination attempts discovered during reconciliation. |

The nested result records have these fields:

```python
SourceReference(
    workspace_id: int,
    host: str,
    model_name: str,
    model_version: str,
    run_id: str,
)

DestinationReference(
    model_name: str,
    model_version: str,
    run_id: str,
    experiment_id: str,
)

PriorAttempt(
    attempt_id: str | None,
    run_id: str | None,
    model_version: str | None,
    status: str,
)
```

`SourceReference`, `DestinationReference`, and `PriorAttempt` are returned data
types; they are not currently package-root exports.

## `PromotionDisposition`

```python
class PromotionDisposition(str, Enum):
    CREATED = "CREATED"
    REUSED = "REUSED"
```

Compare against the enum rather than a raw string:

```python
from model_artifact_promoter import PromotionDisposition

if result.disposition is PromotionDisposition.CREATED:
    print("Created a destination model version")
```

## Structured errors

### `PromotionError`

Operational failures raise `PromotionError`, which exposes:

| Attribute | Type | Description |
|---|---|---|
| `code` | `PromotionErrorCode` | Stable machine-readable failure category. |
| `phase` | `PromotionPhase` | Promotion phase that failed. |
| `retryable` | `bool` | Whether retrying the operation is appropriate. |
| `resources` | `PartialResources` | Source, destination, and retained-transfer identifiers known at failure time. |
| `cause` | `Exception \| None` | Chained diagnostic exception. It is not included by `to_dict()`. |

`to_dict()` returns a serialization-safe record:

```python
from model_artifact_promoter import PromotionError

try:
    result = promote_model_version(request, source, destination)
except PromotionError as error:
    failure = error.to_dict()
    print(failure["code"], failure["phase"], failure["retryable"])
    print(failure["resources"])
```

The dictionary contains `code`, `phase`, `message`, `retryable`, and
`resources`. The resource mapping may include:

- `source_workspace_id`
- `source_model_name`
- `source_model_version`
- `source_run_id`
- `destination_workspace_id`
- `destination_experiment_id`
- `destination_run_id`
- `destination_model_name`
- `destination_model_version`
- `transfer_dir`

### `PromotionPhase`

| Value | Meaning |
|---|---|
| `preflight` | Authentication, workspace identity, namespace, and experiment checks. |
| `source_read` | Source model-version, run, artifact, and metadata resolution. |
| `bundle_build` | Transfer bundle creation or verification. |
| `destination_write` | Destination run and artifact creation or reconciliation. |
| `registration` | Unity Catalog model-version registration. |
| `verification` | Destination provenance, metadata, and checksum verification. |

### `PromotionErrorCode`

Stable error-code values are:

```text
invalid_input
authentication_failed
permission_denied
source_not_found
destination_namespace_not_found
source_run_mismatch
artifact_download_failed
artifact_upload_failed
invalid_model_artifact
manifest_mismatch
checksum_mismatch
metadata_copy_failed
destination_write_failed
destination_conflict
registration_failed
registration_timeout
unexpected_error
```

Use `error.retryable` together with `error.code`; do not infer retryability
only from the code name. A retryable timeout can include the completed
destination run and pending model version in `error.resources`, allowing the
next call to resume safely.

## Behavioral contract

- Exactly one source Unity Catalog model version is selected per call.
- The complete model artifact is copied into one destination experiment run.
- Arbitrary source-run artifacts unrelated to the selected model are not copied.
- Destination artifact contents and manifest checksums are verified before
  success is returned.
- Equivalent completed promotions are reused by default.
- Remote resources created by failed attempts are not automatically deleted.
- The API is synchronous and does not expose a CLI or asynchronous variant.
- Feature Store or Feature Engineering lineage recreation is outside scope.
- Catalog/schema creation, permissions, aliases, stages, webhooks, and Model
  Serving deployment are outside scope.
