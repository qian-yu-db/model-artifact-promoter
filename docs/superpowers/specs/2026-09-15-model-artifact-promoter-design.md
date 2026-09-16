# Model Artifact Promoter Design

Date: 2026-09-15  
Status: Approved in design discussion; awaiting written-spec review

## Summary

`model-artifact-promoter` is a customer-owned Python package for promoting one
specific MLflow Unity Catalog model version between Databricks workspaces. It
copies the selected model artifact into a new destination experiment run and
registers that artifact as a version of a destination Unity Catalog model.

The package is independent of `mlflow-export-import`. It uses public MLflow 3
and Databricks SDK APIs, has no dependency on the forked project, and is
intentionally narrower than a general MLflow migration tool.

## Decision rationale

Three approaches were considered:

1. Continue extending the `mlflow-export-import` fork. This provides broad
   migration behavior but leaves the customer coupled to a large fork whose
   maintenance scope is much wider than one-model promotion.
2. Build this focused package on public MLflow and Databricks SDK APIs. This is
   the selected approach because it gives the customer a small ownership
   surface, explicit compatibility bounds, and behavior shaped around artifact
   promotion rather than general workspace migration.
3. Implement registration directly with Databricks REST endpoints. This offers
   low-level control but would duplicate MLflow client behavior and previously
   exposed the workflow to incomplete `PENDING_REGISTRATION` handling.

The selected approach accepts a modest amount of purpose-built transfer and
reconciliation code in exchange for removing the fork dependency. The narrow
scope—simple, non-Feature-Store models—is what keeps that code maintainable.

## Goals

- Promote exactly one source model version identified by fully qualified model
  name and version.
- Validate an optional expected source run ID as a safety guard.
- Copy the complete model artifact directory without copying the complete
  source experiment run.
- Create a destination experiment when it is missing.
- Create the destination registered model when it is missing, or append a new
  version when it exists.
- Support explicit Databricks profiles and caller-injected clients.
- Support interactive users and service principals through Databricks unified
  authentication.
- Be safe to retry and idempotent by default.
- Produce verifiable provenance, manifests, and artifact checksums.
- Fail explicitly without silently dropping artifacts or requested metadata.

## Non-goals

- Feature Store or Feature Engineering model migration and lineage recreation.
- Full experiment, run, registered-model, permission, webhook, or alias
  migration.
- Catalog or schema creation.
- Workspace Model Registry support; Unity Catalog is required.
- Automatic alias movement or deployment to Model Serving.
- Copying arbitrary source run artifacts unrelated to the selected model.
- Automatic deletion of failed or incomplete remote resources.
- Raw Databricks REST calls or private MLflow APIs.
- An asynchronous API in the initial release. The public SDK clients and this
  package are synchronous.

## Supported environment

- Python 3.10 through 3.12.
- MLflow `>=3.1,<4`.
- `databricks-sdk>=0.60,<1`.
- Source and destination model registries in Unity Catalog.
- Models whose artifacts can be registered independently of Feature Store
  lineage.

The package is delivered as a standard wheel and source distribution built
from `pyproject.toml`. It exposes a Python API only in the initial release; a
CLI is outside the initial scope.

## User experience

### Profile-based authentication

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
    destination_experiment_name="/Users/mlops@example.com/promotions/customer_churn",
    expected_source_run_id="3d7833d8c9c84237b51c44c144c3e528",
    metadata=MetadataSelection.essential(),
)

result = promote_model_version(
    request,
    source=WorkspaceConnection.from_profile("source-profile"),
    destination=WorkspaceConnection.from_profile("destination-profile"),
)
```

A profile name is mandatory for `from_profile`; a missing or blank value is
invalid. The package never silently selects `DEFAULT`. A caller may explicitly
choose a profile named `DEFAULT`.

Named profiles can use user OAuth, PAT authentication, or OAuth machine-to-
machine credentials for a service principal. The package does not accept or
log token strings itself.

### Injected clients

```python
source = WorkspaceConnection.from_clients(
    mlflow_client=source_mlflow_client,
    workspace_client=source_workspace_client,
)
destination = WorkspaceConnection.from_clients(
    mlflow_client=destination_mlflow_client,
    workspace_client=destination_workspace_client,
)

result = promote_model_version(request, source=source, destination=destination)
```

The caller owns construction, workspace alignment, and credential lifecycle
for injected clients.
The injected `MlflowClient.tracking_uri` must remain resolvable in the current
process because MLflow's public artifact-download helper uses that URI for
logged-model and DBFS artifact access. The package validates this before
transfer. When both clients expose comparable public host information, the
package rejects a detectable workspace mismatch; otherwise correct alignment
is an explicit caller responsibility. The package never changes MLflow's
process-global tracking or registry URI.

## Public API

### `PromotionRequest`

An immutable data class with these fields:

- `source_model_name: str`
- `source_model_version: str | int`
- `destination_model_name: str`
- `destination_experiment_name: str`
- `expected_source_run_id: str | None = None`
- `metadata: MetadataSelection = MetadataSelection.essential()`
- `transfer_dir: Path | None = None`
- `registration_timeout_seconds: float = 600`
- `force_new_version: bool = False`

Model names must have the Unity Catalog `catalog.schema.model` form. A source
version is normalized to a positive numeric string. A supplied expected run ID
must be non-empty; only `None` means the guard is omitted. The destination
experiment name must be absolute. A leading `/Workspace` is accepted and
normalized to the MLflow experiment path.

### `WorkspaceConnection`

Represents one workspace identity and contains one `MlflowClient` and one
`WorkspaceClient`. It has two constructors:

- `WorkspaceConnection.from_profile(profile: str)`
- `WorkspaceConnection.from_clients(mlflow_client, workspace_client)`

The profile constructor creates the MLflow client with an explicit Databricks
tracking URI and Databricks Unity Catalog registry URI for that profile. The
client constructor probes both clients and rejects a workspace mismatch when
their public connection information makes the mismatch detectable.

### `MetadataSelection`

An immutable data class created through explicit factories:

- `MetadataSelection.essential()`
- `MetadataSelection.allowlisted(...)`
- `MetadataSelection.all_user_defined()`

The allowlisted factory accepts exact parameter, metric, run-tag, and model-
version-tag keys. Regular expressions and wildcard matching are not supported
in the initial release.

### `PromotionResult`

Contains:

- `disposition`, either `CREATED` or `REUSED`
- source workspace ID, model name, version, and run ID
- destination model name, model version, run ID, and experiment ID
- promotion ID and manifest SHA-256
- retained transfer directory when applicable
- references to earlier failed attempts encountered during reconciliation

### `PromotionError`

Described in [Error model](#error-model). It provides `to_dict()` so artifact
orchestration workflows can emit structured failure records.

## Architecture

```text
Customer workflow
  -> promote_model_version(request, source, destination)
      -> PreflightValidator
      -> SourceReader
      -> TransferBundle
      -> DestinationWriter
      -> RegistrationVerifier
      -> PromotionResult
```

Each component has one responsibility and communicates through immutable data
objects. Client-facing code depends on public `MlflowClient` and
`WorkspaceClient` behavior. Filesystem code has no Databricks dependency and
can be tested locally.

### `PreflightValidator`

- Validates request syntax and non-empty optional guards.
- Authenticates both explicit connections.
- Verifies profile-created client pairs identify the same workspace and rejects
  detectable mismatches for injected pairs.
- Exercises the supplied registry clients with fully qualified model names;
  profile-created clients are configured explicitly for Unity Catalog, while
  injected clients are required by contract to be Unity Catalog clients.
- Confirms the destination catalog and schema exist; it never creates them.
- Resolves or creates the destination experiment. When needed, it creates the
  experiment's parent workspace directory before calling the public MLflow
  experiment API.
- Checks destination permissions as far as public read operations allow.

### `SourceReader`

- Fetches the exact registered model version with `MlflowClient`.
- Reads its source run ID and compares it to `expected_source_run_id` whenever
  that argument is not `None`.
- Resolves the public model-version download URI.
- Downloads the artifact with MLflow's public artifact API using the source
  connection's explicit tracking URI.
- Normalizes the downloaded model directory and requires `MLmodel` at its
  root.
- Parses `MLmodel` as YAML and rejects an invalid or empty document.
- Rejects symbolic links and paths that escape the artifact root.
- Reads only the metadata selected by `MetadataSelection`.

### `TransferBundle`

A transfer bundle is a local directory:

```text
<bundle>/
  manifest.json
  manifest.sha256
  model/
    MLmodel
    ...all model artifact files...
```

`manifest.json` uses a versioned schema and canonical JSON encoding. It
contains:

- schema and package versions
- deterministic promotion ID and creation time
- source workspace ID and normalized host
- source model name, model version, run ID, and artifact URI
- destination model name and experiment name
- selected descriptions and metadata
- one record per model file with relative path, size, and SHA-256

`manifest.sha256` contains the digest of canonical `manifest.json`. No token,
client secret, refresh token, or authorization header is written to the
bundle.

If `transfer_dir` is supplied, the bundle is placed beneath it using the
promotion ID and is retained. Existing content is reused only after complete
manifest and file verification. Without `transfer_dir`, a temporary bundle is
deleted after the invocation; its path is not promised after failure.

### `DestinationWriter`

- Creates a new destination run in the resolved experiment with a clear
  promotion run name and provenance tags.
- Copies selected parameters, metric histories, and run tags.
- Verifies the selected run metadata before registration so a model version is
  never created from a partially populated promotion run.
- Uploads the entire validated `model/` directory under the destination run's
  `model` artifact path using `MlflowClient.log_artifacts`.
- Downloads the uploaded directory through the destination client and compares
  its file set, sizes, and checksums to the manifest.
- Marks an incompletely transferred run `FAILED`.
- Marks a completely uploaded and verified run `FINISHED` before registration.
- Creates the destination registered model when it is missing. If created, it
  copies the source registered-model description. An existing registered
  model's description and tags remain untouched.

### `RegistrationVerifier`

- Registers `runs:/<destination-run-id>/model` by calling the public MLflow
  model-version API with the destination client.
- Includes provenance and manifest tags in the creation request.
- Waits until the destination version reaches `READY`, a terminal failure, or
  the configured timeout.
- Applies and verifies the source model-version description and selected
  model-version tags.
- Resolves the destination version's download URI, downloads it, and compares
  the registered artifact file set and checksums to the transfer manifest.
- Returns success only when registration, metadata, provenance, and artifact
  verification all pass.

## End-to-end data flow

1. Validate the request and both workspace connections.
2. Verify the destination catalog and schema and resolve the destination
   experiment.
3. Resolve the exact source model version and source run.
4. Enforce the optional expected-run-ID guard.
5. Compute the deterministic promotion ID and reconcile previous attempts.
6. Resolve and download the source model-version artifact.
7. Validate `MLmodel`, paths, file completeness, and requested metadata.
8. Generate and verify the local transfer manifest and checksums.
9. Create a destination run and write selected run metadata.
10. Upload and checksum-verify the destination run's `model` directory.
11. Finish the verified destination run.
12. Create the destination registered model when absent.
13. Register the destination run artifact as a model version.
14. Wait for `READY` and apply selected version metadata.
15. Download and checksum-verify the registered destination artifact.
16. Return `PromotionResult`.

## Idempotency and reconciliation

The base promotion ID is a SHA-256 digest of the source workspace identity,
source model name, source model version, source run ID, and destination model
name. It is recorded on the destination run and model version in the reserved
`model_artifact_promoter.*` tag namespace.

Before creating a run or version, the package lists versions of the named
destination model and inspects their provenance tags and run IDs. It does not
blindly retry a create request whose response was ambiguous.

Default reconciliation behavior:

- Matching `READY` version with verified provenance, manifest, and artifacts:
  return it as `REUSED`.
- Matching `READY` version with conflicting run metadata or artifacts: raise a
  non-retryable destination-conflict error; do not create a duplicate.
- Matching `READY` version with only missing mutable model-version description
  or tags: repair and verify that metadata before returning `REUSED`.
- Matching `PENDING_REGISTRATION` version: resume polling and verification; do
  not create another version.
- Fully uploaded, checksum-verified destination run without a model version:
  resume registration from that run.
- Incomplete or failed destination run: retain its identifiers, ensure its run
  status is `FAILED`, and create a fresh attempt.
- Terminal failed model version: retain and report it, then create a fresh
  attempt.

`force_new_version=True` intentionally bypasses reuse of a healthy version.
The base provenance remains the same, while a unique attempt ID distinguishes
the deliberate additional version.

## Metadata contract

### Essential mode

Essential mode always writes:

- source workspace ID and normalized host
- source model name and version
- source run ID
- promotion and attempt IDs
- manifest SHA-256
- package and manifest-schema versions
- promotion timestamp
- source model-version description
- source registered-model description only when the destination model is
  created

It does not copy source run parameters, metrics, or user-defined tags.

### Allowlisted mode

The caller selects exact keys through:

- `parameter_keys`
- `metric_keys`
- `run_tag_keys`
- `model_version_tag_keys`

Parameters retain their source string values. For each selected metric, the
package obtains and writes the complete metric history, preserving value,
step, and timestamp. Tags are copied to the corresponding run or model
version.

### All-user-defined mode

This explicit opt-in copies all source run parameters, complete metric
histories, run tags, and model-version tags except protected tags.

Tags beginning with `mlflow.`, `databricks.`, or
`model_artifact_promoter.` are protected and never copied from the source.
Aliases and stages are never copied because they express destination
environment policy.

Missing allowlisted keys, unsupported values, invalid destination keys, and
metadata write failures are errors. The package never silently omits requested
metadata. A `READY` version is reused only after required provenance and
manifest metadata are verified. Missing mutable model-version description or
tags are reapplied before reuse. A destination run metadata or artifact
mismatch is treated as a destination conflict rather than repaired or bypassed
with an automatic duplicate.

## Error model

Every operational failure is represented by `PromotionError`. It contains:

- stable error `code`
- failed `phase`
- human-readable message
- `retryable` boolean
- source and destination references
- any destination experiment, run, registered-model, and model-version IDs
  already created
- retained transfer directory when configured
- original exception as the chained cause

Initial phases are `PREFLIGHT`, `SOURCE_READ`, `BUNDLE_BUILD`,
`DESTINATION_WRITE`, `REGISTRATION`, and `VERIFICATION`.

Initial error-code families cover invalid input, authentication, permission,
missing source, missing destination catalog/schema, run-ID mismatch, artifact
download/upload, invalid model artifact, manifest/checksum mismatch, metadata
copy, destination conflict, registration failure, and registration timeout.
Codes are part of the public compatibility contract.

## Retry behavior

Read operations, artifact downloads, and artifact uploads retry transient
network failures, HTTP 429, and server-side 5xx errors with bounded exponential
backoff, jitter, and `Retry-After` handling. Retries have a finite attempt and
elapsed-time budget.

Authentication errors, permission errors, missing resources, invalid model
artifacts, run-ID mismatches, and checksum mismatches are not retryable.

Run creation and model-version creation are never retried blindly. After an
ambiguous response, the package reconciles by promotion ID, attempt ID,
destination run ID, and model-version provenance before deciding whether to
resume or raise an error.

A registration timeout raises a retryable `PromotionError` containing the
finished destination run and pending model-version identifiers. A later call
resumes polling that version instead of creating a duplicate. No failure path
automatically deletes remote resources.

## Security and operational behavior

- Credentials remain under Databricks unified authentication or caller-owned
  client construction.
- Logs redact known authorization fields and never serialize client objects.
- Artifact paths are confined to the bundle root and symbolic links are
  rejected.
- Manifests can contain source metadata selected by the caller, so retained
  bundles must be handled as customer data.
- Destination catalog, schema, experiment, and model permissions are enforced
  by Databricks. The package does not elevate privileges.
- Logs include phases, promotion ID, attempt ID, and resource IDs without
  logging model file contents.

## Testing strategy

### Unit tests

Client protocols and fakes cover:

- validation and connection mismatch
- manifest generation and canonical hashing
- path confinement and symbolic-link rejection
- invalid and empty `MLmodel` files
- metadata selection and protected-tag exclusion
- complete metric-history preservation
- error classification and structured serialization
- transient retry limits and backoff decisions
- every idempotency and reconciliation branch
- run-state transitions after partial failures
- registration timeout followed by safe resume

### Local artifact tests

Temporary directories test interrupted copies, missing files, extra files,
checksum corruption, retained transfer directories, and verified bundle reuse.
These tests require no Databricks credentials.

### Databricks integration tests

Integration tests are opt-in and require explicit source and destination
profiles. They never select a profile automatically. Test resources use a
unique prefix, and cleanup targets only resources created by that test run.

The live suite verifies:

- destination model creation and append-to-existing-model behavior
- destination experiment creation
- complete artifact and checksum preservation
- registration reaches `READY`
- a simple destination model loads and produces the same prediction
- repeated promotion returns `REUSED`
- `force_new_version=True` creates another version
- metadata allowlists and full metric histories
- a user OAuth run and a service-principal OAuth run
- missing catalog/schema, authentication, and permission failures

## Compatibility and release strategy

CI runs:

- unit and local artifact tests on Python 3.10, 3.11, and 3.12
- an oldest-supported job using the lower dependency bounds
- a newest-compatible job using current MLflow 3 and Databricks SDK releases
- wheel and source-distribution builds
- installation and import smoke tests in a clean virtual environment

Before release, the built wheel runs the live two-workspace smoke test. Runtime
dependencies have upper major-version bounds. Dependency update automation may
open changes, but those changes are merged only after unit tests and the live
smoke test pass.

The package uses semantic versioning. Public data-class fields, exception
codes, and manifest schemas are compatibility surfaces. Each manifest carries
an independent integer schema version. A future incompatible manifest change
requires a new schema version and an explicit reader or a clear unsupported-
schema error.

## Acceptance criteria

The initial release is complete when:

1. A caller can promote one simple Unity Catalog model version between two
   explicitly authenticated Databricks workspaces.
2. The resulting destination version reaches `READY` and its artifact file set
   and checksums match the source.
3. Only one destination experiment run is created for a successful attempt.
4. The destination model is created when absent and receives a new version
   when present.
5. Repeating the same request returns the existing verified version unless
   `force_new_version=True`.
6. Profile and injected-client authentication both work, including an OAuth
   service principal.
7. Essential and allowlisted metadata policies behave exactly as documented.
8. Partial transfers cannot report success, and retryable interruptions resume
   without blind duplicate registration.
9. No code imports `mlflow_export_import`, calls private MLflow APIs, or sends
   raw model-registration REST requests.
10. Unit, package-installation, and live Databricks smoke tests pass for the
    supported compatibility matrix.
