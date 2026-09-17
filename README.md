# model-artifact-promoter

`model-artifact-promoter` promotes one MLflow Unity Catalog model version
between explicitly authenticated Databricks workspaces. It copies the complete
model artifact into a new destination experiment run, registers that artifact
as a destination model version, and verifies provenance and checksums before
reporting success.

The initial release supports Python 3.10–3.12, MLflow `>=3.1,<4`, and
`databricks-sdk>=0.60,<1`. It is a synchronous Python API; there is no CLI or
asynchronous API.

## Install

Install a built wheel in an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install model_artifact_promoter-0.1.0-py3-none-any.whl
```

For contributor development:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

## Authentication

Every promotion requires separate, explicit source and destination
connections. `WorkspaceConnection.from_profile()` rejects a missing or blank
profile name and never silently selects `DEFAULT`. You can explicitly pass a
profile whose name is `DEFAULT`, but this is a deliberate caller choice.

Named Databricks profiles may use a user OAuth login, a personal access token
(PAT), or OAuth M2M for a service principal. For example, create two user OAuth
profiles without placing credentials in this repository:

```bash
databricks auth login --host https://source-workspace.example.com --profile source-user
databricks auth login --host https://destination-workspace.example.com --profile destination-user
```

For PAT authentication, configure the same two named profiles and enter each
token only at the secure prompt:

```bash
databricks configure --host https://source-workspace.example.com --profile source-pat
databricks configure --host https://destination-workspace.example.com --profile destination-pat
```

An OAuth M2M profile uses `auth_type = oauth-m2m`, the workspace host, the
service-principal application/client ID, and its client secret. The following
is a template for `~/.databrickscfg`; replace placeholders only in the local
credential file, restrict its permissions, and never commit or log it:

```ini
[source-sp]
host = https://source-workspace.example.com
auth_type = oauth-m2m
client_id = <source-service-principal-application-id>
client_secret = <source-secret-from-your-secret-manager>

[destination-sp]
host = https://destination-workspace.example.com
auth_type = oauth-m2m
client_id = <destination-service-principal-application-id>
client_secret = <destination-secret-from-your-secret-manager>
```

The two profiles can represent two users, two service principals, or another
explicit combination supported by Databricks unified authentication. The
package accepts profile names—not token or secret strings—and does not log
credentials.

## Promote with named profiles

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
    source=WorkspaceConnection.from_profile("source-user"),
    destination=WorkspaceConnection.from_profile("destination-user"),
)
print(result.disposition.value, result.destination.model_version)
```

Use the same code with `source-pat` and `destination-pat`, or `source-sp` and
`destination-sp`, for the other named authentication modes above.

Model names must be fully qualified as `catalog.schema.model`; the package
requires Unity Catalog. The source version is a positive integer. The optional
`expected_source_run_id` guard fails the promotion if the selected source
version resolves to a different run. The destination experiment path must be
absolute. The destination catalog and schema must already exist, while the
destination experiment and registered model are created when absent.
`registration_timeout_seconds` controls the synchronous registration wait and
defaults to 600 seconds.

Metadata selection is explicit:

```python
metadata = MetadataSelection.allowlisted(
    parameter_keys=("training_dataset",),
    metric_keys=("accuracy",),
    run_tag_keys=("team",),
    model_version_tag_keys=("validation_status",),
)
```

`MetadataSelection.essential()` copies only required provenance and model
descriptions. `MetadataSelection.all_user_defined()` is an explicit opt-in to
copy all user-defined parameters, complete metric histories, run tags, and
model-version tags. Protected `mlflow.`, `databricks.`, and
`model_artifact_promoter.` tags are never copied; aliases and stages are also
not copied. The internal
`model_artifact_promoter.registration_create_owner` run parameter is likewise
never copied and cannot be allowlisted, so a promoted model can safely be used
as the source of a later promotion.

## Promote with injected clients

Callers that construct clients themselves can inject an aligned
`MlflowClient` and `WorkspaceClient` pair for each workspace:

```python
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from model_artifact_promoter import (
    PromotionRequest,
    WorkspaceConnection,
    promote_model_version,
)

source_profile = "source-sp"
destination_profile = "destination-sp"

request = PromotionRequest(
    source_model_name="dev_catalog.ml.customer_churn",
    source_model_version=5,
    destination_model_name="prod_catalog.ml.customer_churn",
    destination_experiment_name="/Shared/promotions/customer_churn",
)

source = WorkspaceConnection.from_clients(
    mlflow_client=MlflowClient(
        tracking_uri=f"databricks://{source_profile}",
        registry_uri=f"databricks-uc://{source_profile}",
    ),
    workspace_client=WorkspaceClient(profile=source_profile),
)
destination = WorkspaceConnection.from_clients(
    mlflow_client=MlflowClient(
        tracking_uri=f"databricks://{destination_profile}",
        registry_uri=f"databricks-uc://{destination_profile}",
    ),
    workspace_client=WorkspaceClient(profile=destination_profile),
)

result = promote_model_version(request, source=source, destination=destination)
```

The caller owns client construction, credential lifetime, Unity Catalog
registry configuration, and source/destination alignment. The injected MLflow
client must expose a tracking URI that remains resolvable for public artifact
downloads. Detectable client host mismatches are rejected; otherwise correct
alignment remains the caller's responsibility. The package does not change
MLflow's process-global tracking or registry URI.

## Retry, reuse, and transfer retention

A successful new destination version returns disposition `CREATED`. Repeating
the same request reconciles and verifies the earlier version, then returns
`REUSED` rather than creating a duplicate. Pending registrations and complete
runs are resumed safely. Failed attempts are retained in the result. Set
`force_new_version=True` only when an intentional additional destination
version is required.

By default, the verified transfer bundle is created in a temporary directory
and removed when the call ends; its path is not promised after failure. To
retain a bundle for audit or transport, set `transfer_dir=Path(...)`. The
promotion-ID subdirectory is retained and exposed in the result or structured
error. Existing bundle content is reused only after its manifest and every
file are verified. Retained manifests can contain selected customer metadata
and should be protected as customer data. Credentials are never written to a
bundle.

Failures never automatically delete remote experiments, runs, registered
models, or versions. A retryable registration timeout reports the finished run
and pending version so a later call can resume instead of duplicating work.

## Structured errors

Operational failures raise `PromotionError`. Its stable code, phase,
retryability, partial resource identifiers, and retained transfer directory
are available as attributes and as a serialization-safe dictionary:

```python
from model_artifact_promoter import PromotionError

try:
    result = promote_model_version(request, source=source, destination=destination)
except PromotionError as error:
    failure_record = error.to_dict()
    print(failure_record["code"], failure_record["phase"])
    if error.retryable:
        schedule_retry(failure_record)
```

The chained exception is available as `error.cause` for diagnostics but is
not serialized by `to_dict()`.

## Scope and non-goals

This package intentionally does not provide:

- Feature Store or Feature Engineering model migration or lineage recreation.
- Full experiment, run, registered-model, permission, webhook, or alias migration.
- Catalog or schema creation.
- Workspace Model Registry support; Unity Catalog is required.
- Automatic alias movement or deployment to Model Serving.
- Copying arbitrary source-run artifacts unrelated to the selected model.
- Automatic deletion of failed or incomplete remote resources.
- Raw Databricks REST calls or private MLflow APIs.
- An asynchronous API. The public SDK clients and this package are synchronous.

It also does not expose a CLI in the initial release. Regular expressions and
wildcards in metadata allowlists are unsupported.

## Compatibility and releases

The package uses semantic versioning. Public data-class fields and stable
`PromotionError` codes are compatibility surfaces governed by the package
version.

`manifest.json` has a separate integer schema version. That number can change
independently of the package's semantic version when the manifest format
changes. Future unsupported manifest versions fail explicitly; they are never
guessed, silently interpreted, or silently upgraded.

CI runs the unit suite on Python 3.10, 3.11, and 3.12, tests declared lower
bounds and latest compatible dependencies, builds the Hatchling wheel and
source distribution, and installs the wheel into a clean environment. Live
two-workspace Databricks tests are available only through the manually
dispatched, environment-protected smoke workflow. Run both its user/PAT and
OAuth M2M service-principal jobs before publishing `0.1.0`.

See the [design specification](docs/superpowers/specs/2026-09-15-model-artifact-promoter-design.md)
and [integration test guide](tests/integration/README.md) for the full behavior
and live test configuration.
