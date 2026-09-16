# Task 9 Report: Idempotency and Reconciliation

## Implementation and Files

- Added `src/model_artifact_promoter/reconcile.py` with
  `ReconciliationAction`, `ReconciliationDecision`, and
  `decide_reconciliation()`.
- Added `tests/unit/test_reconcile.py` with the required decision table plus
  pagination, exact promotion matching, stable manifest identity, incomplete
  and foreign states, registration-owner safety, and force-new coverage.
- Destination model versions are searched with the exact model-name filter;
  version and run searches consume every page and re-check exact promotion
  identity in Python.
- Every matching object must carry one valid, globally consistent manifest
  SHA-256, schema version, package version, and promotion timestamp.
- Default reconciliation selects the highest numeric READY version, resumes
  exactly one pending version, or resumes a finished VERIFIED versionless run.
  Multiple pending or versionless resume candidates are conflicts.
- Ruling R6 is preserved: registration owner/create-issued state never changes
  a finished VERIFIED versionless run from `RESUME_RUN`; registration remains
  the sole duplicate-create arbitrator.
- Failed and incomplete attempts are retained as diagnostics. RUNNING
  incomplete transfers are best-effort moved to FAILED only before
  `START_NEW`. No remote resource is deleted.
- Force-new bypasses reuse while preserving remote manifest identity; identity
  conflicts remain blocking.

## TDD Evidence

### Initial RED

Command:

```text
.venv/bin/python -m pytest tests/unit/test_reconcile.py -v
```

Result: exit 2, 0 tests collected, 1 collection error.

```text
E   ModuleNotFoundError: No module named 'model_artifact_promoter.reconcile'
=========================== short test summary info ============================
ERROR tests/unit/test_reconcile.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
=============================== 1 error in 0.11s ===============================
```

### Self-review Regression RED

Command:

```text
.venv/bin/python -m pytest tests/unit/test_reconcile.py::test_running_run_for_failed_version_is_best_effort_failed -v
```

Result: exit 1.

```text
collected 1 item
tests/unit/test_reconcile.py::test_running_run_for_failed_version_is_best_effort_failed FAILED [100%]
E   AssertionError: Expected 'set_terminated' to be called once. Called 0 times.
============================== 1 failed in 0.11s ===============================
```

### GREEN (Focused)

Command:

```text
.venv/bin/python -m pytest tests/unit/test_reconcile.py -v
```

Result: exit 0.

```text
collected 26 items
============================== 26 passed in 0.04s ==============================
```

### Full Suite

Command:

```text
.venv/bin/python -m pytest -v
```

Result: exit 0.

```text
collected 164 items
============================= 164 passed in 0.69s ==============================
```

Diff validation:

```text
git diff --check
exit 0
```

## Self-review

- Confirmed only public `MlflowClient` search and run-update methods are used.
- Confirmed both searches paginate before a decision and foreign promotion IDs
  cannot influence action or manifest identity.
- Confirmed safe reads and the idempotent FAILED state update are the only
  operations wrapped in bounded retry; no create operation occurs here.
- Confirmed model versions and runs are never deleted or otherwise hidden from
  `prior_attempts` diagnostics.
- Confirmed a VERIFIED run with either immutable owner state or create-issued
  state remains `RESUME_RUN` for a default request.
- Confirmed all four manifest identity fields are returned for reuse, resume,
  failed retry, and force-new decisions, and are all `None` only without a
  prior remote attempt.

## Concerns

- No blocking concerns. Public MLflow pagination tokens and concurrent remote
  state transitions remain subjects for the later live Databricks integration
  suite.

## Commit

```text
feat: reconcile prior promotion attempts
```

## Review Fix Round 1

### Changed Behavior

- `force_new_version=True` now starts a new attempt even when multiple pending
  model versions are visible.
- Default reconciliation still raises `DESTINATION_CONFLICT` for multiple
  pending versions.
- Stable manifest identity validation still runs before action selection, so
  incomplete or conflicting identity remains blocking under force.

### TDD Evidence

RED command:

```text
.venv/bin/python -m pytest tests/unit/test_reconcile.py::test_force_new_starts_new_with_multiple_pending_versions -v
```

RED result:

```text
collected 1 item
tests/unit/test_reconcile.py::test_force_new_starts_new_with_multiple_pending_versions FAILED [100%]
E   model_artifact_promoter.errors.PromotionError: multiple pending destination model versions were found
============================== 1 failed in 0.09s ===============================
```

Focused GREEN command and result:

```text
.venv/bin/python -m pytest tests/unit/test_reconcile.py -v
collected 27 items
============================== 27 passed in 0.04s ==============================
```

Full-suite command and result:

```text
.venv/bin/python -m pytest -v
collected 165 items
============================= 165 passed in 0.81s ==============================
```

Diff validation:

```text
git diff --check
exit 0
```

### Self-review

- The production change is limited to gating the multiple-pending conflict on
  the default, non-force path.
- The existing default multiple-pending conflict test remains green.
- The existing forced conflicting-manifest-identity test remains green because
  identity validation is action-independent and precedes force handling.
- No search, retry, mutation, deletion, or registration ownership behavior was
  changed.

### Concerns

- No blocking concerns. The separately ledgered report-file hygiene Minor was
  intentionally left unchanged in this fix round.

### Commit

```text
fix: honor force with pending versions
```
