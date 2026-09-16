# Task 3 Report: Bounded Retry Policy for Safe Operations

## Implementation

Implemented `model_artifact_promoter.retry` with the public API required by the task brief:

- `RetryPolicy`, an immutable policy with defaults of five attempts, 60 seconds, 0.5-second base delay, and 8-second maximum delay.
- `DEFAULT_RETRY_POLICY` using those defaults.
- `is_transient_exception()`, classifying `requests.ConnectionError`, `requests.Timeout`, and HTTP statuses 429, 500, 502, 503, and 504. Statuses are read through a public `get_http_status_code()` method, `status_code` attribute, or response status.
- `call_with_retry()`, accepting a zero-argument operation and injectable sleep, monotonic clock, and random source for deterministic tests. It applies capped exponential backoff, optional `Retry-After`, jitter, attempt limits, and elapsed-time limits, and reraises the final or non-transient error.

Policy construction validates positive attempt and elapsed-time budgets, nonnegative delays, and `max_delay >= base_delay`.

The helper is intentionally not integrated into run creation or model-version creation, and no existing promotion workflow was modified.

## Files changed

- `src/model_artifact_promoter/retry.py` — new retry policy, classification, and execution helper.
- `tests/unit/test_retry.py` — deterministic tests for transient retries, non-transient propagation, HTTP status classification, `Retry-After`, attempt limits, and invalid policies.

## Self-review

- Confirmed all test dependencies use public `requests` behavior and deterministic injected timing/random functions.
- Confirmed retry delays are bounded by policy before jitter and are rejected when the elapsed budget would be exceeded.
- Confirmed non-transient failures are not retried and transient failures reraised after the attempt budget.
- Confirmed the new API is isolated in `retry.py`; package initialization and existing modules were left unchanged.
- `git diff --check` completed without whitespace errors.

## Concerns

- `Retry-After` is converted with `float()` as specified; malformed header values will raise `ValueError` rather than preserve the original exception.
- The helper is intentionally not used by any workflow yet; later integration must limit it to safe zero-argument reads, downloads, and uploads.

## TDD commands and results

### RED

Command:

```bash
.venv/bin/python -m pytest tests/unit/test_retry.py -v
```

Result: collection failed as expected because the production module did not yet exist:

```text
collected 0 items / 1 error
ModuleNotFoundError: No module named 'model_artifact_promoter.retry'
exit_code=2
```

### GREEN

Command:

```bash
.venv/bin/python -m pytest tests/unit/test_retry.py -v
```

Result:

```text
collected 13 items
13 passed in 2.32s
```

### Full current suite

Command:

```bash
.venv/bin/python -m pytest -v
```

Result:

```text
collected 35 items
35 passed in 2.07s
```
