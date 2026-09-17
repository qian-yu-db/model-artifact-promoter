# Opt-in Databricks integration tests

These tests create real MLflow experiments, runs, Unity Catalog registered
models, and model versions in two Databricks workspaces. They never select a
profile implicitly: there is no `DEFAULT` fallback. Keep the source and
destination profiles, namespaces, and destination experiment root explicit.
The profile gate also rejects source and destination profiles that resolve to
the same workspace ID.

## Local user-profile run

The named profiles may use a personal access token or a user OAuth login. Set
all five variables; blank values are rejected. The namespaces must each be
`catalog.schema`, and the destination experiment root must be an absolute,
writable workspace path. The source test experiment is created with a unique
name directly under `/Shared`.

```bash
.venv/bin/python -m pytest tests/integration --collect-only -q

MAP_SOURCE_PROFILE=source-profile \
MAP_DESTINATION_PROFILE=destination-profile \
MAP_SOURCE_NAMESPACE=dev_catalog.ml \
MAP_DESTINATION_NAMESPACE=prod_catalog.ml \
MAP_DESTINATION_EXPERIMENT_ROOT=/Users/team/model-promotions \
.venv/bin/python -m pytest tests/integration/test_databricks_promotion.py -m databricks -v
```

Collection performs no authentication and no remote calls. Running without
the complete variables skips the tests and lists the missing variable names.

## Service-principal OAuth M2M run

Use separate profiles backed by OAuth M2M credentials and a separate explicit
set of variables:

```bash
MAP_SP_SOURCE_PROFILE=source-sp-profile \
MAP_SP_DESTINATION_PROFILE=destination-sp-profile \
MAP_SP_SOURCE_NAMESPACE=dev_catalog.ml \
MAP_SP_DESTINATION_NAMESPACE=prod_catalog.ml \
MAP_SP_DESTINATION_EXPERIMENT_ROOT=/Shared/model-promotions \
.venv/bin/python -m pytest tests/integration/test_service_principal.py \
  -m "databricks and service_principal" -v
```

For CI, `write_test_profiles.py` can create two short-lived profiles from
masked environment secrets. It supports token and OAuth M2M authentication,
writes mode `0600`, and prints no configuration or credential values:

```bash
python tests/integration/write_test_profiles.py \
  --auth oauth-m2m --output "$DATABRICKS_CONFIG_FILE"
```

OAuth M2M requires `MAP_SOURCE_HOST`, `MAP_SOURCE_CLIENT_ID`,
`MAP_SOURCE_CLIENT_SECRET`, and the corresponding `MAP_DESTINATION_*` values.
Token mode requires each side's `HOST` and `TOKEN`. Store the output in an
ephemeral location and remove it after the CI job.

## Ownership and cleanup

Every test resource contains a timestamp-and-random session suffix plus a
per-test suffix. Cleanup uses only exact names and IDs recorded when the test
created a resource. Before every deletion, it verifies the exact record and
checks that the generated name's final component contains the session suffix;
it never discovers deletion targets with a wildcard.

Set `MAP_KEEP_TEST_RESOURCES=1` to retain resources for investigation. The
finalizer then prints only non-secret resource names and IDs and performs no
deletions.
