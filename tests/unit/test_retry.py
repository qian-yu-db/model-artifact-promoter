from types import SimpleNamespace

import pytest
import requests

from model_artifact_promoter.retry import RetryPolicy, call_with_retry, is_transient_exception


# Production break caught: transient failures must be retried with bounded exponential backoff.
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


# Production break caught: non-transient failures must propagate without retrying.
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


def raise_or_return(value):
    if isinstance(value, Exception):
        raise value
    return value


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
# Production break caught: transient HTTP status responses must be classified for retry.
def test_transient_http_status_is_retried(status):
    error = SimpleNamespace(status_code=status)
    assert is_transient_exception(error) is True


# Production break caught: an HTTP Retry-After header must set the minimum retry delay.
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


# Production break caught: the attempt budget must reraise the final transient error.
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
# Production break caught: invalid retry budgets and delays must be rejected at policy construction.
def test_invalid_policy_is_rejected(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_attempts", 1.5),
        ("max_attempts", True),
        ("max_attempts", float("nan")),
        ("max_attempts", float("inf")),
        ("max_elapsed_seconds", float("nan")),
        ("max_elapsed_seconds", float("inf")),
        ("base_delay", float("nan")),
        ("max_delay", float("nan")),
        ("max_delay", float("inf")),
    ],
)
# Production break caught: non-finite and inappropriate numeric values must not disable retry limits.
def test_non_finite_or_inappropriate_numeric_policy_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        RetryPolicy(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_attempts", "5"),
        ("max_elapsed_seconds", "60"),
        ("base_delay", "0.5"),
        ("max_delay", "8"),
    ],
)
# Production break caught: non-numeric policy values must be rejected with the public validation error.
def test_non_numeric_policy_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        RetryPolicy(**{field: value})


def test_elapsed_budget_stops_before_an_over_budget_sleep():
    calls = 0
    sleeps = []

    def operation():
        nonlocal calls
        calls += 1
        raise requests.ConnectionError("offline")

    with pytest.raises(requests.ConnectionError, match="offline"):
        call_with_retry(
            operation,
            policy=RetryPolicy(
                max_attempts=5,
                max_elapsed_seconds=1,
                base_delay=2,
                max_delay=4,
            ),
            sleep=sleeps.append,
            monotonic=lambda: 0,
            random_value=lambda: 0,
        )

    assert calls == 1
    assert sleeps == []


def test_max_delay_caps_jitter_on_later_attempts():
    outcomes = [
        requests.ConnectionError("first"),
        requests.ConnectionError("second"),
        "ok",
    ]
    sleeps = []

    result = call_with_retry(
        lambda: raise_or_return(outcomes.pop(0)),
        policy=RetryPolicy(
            max_attempts=3,
            max_elapsed_seconds=30,
            base_delay=2,
            max_delay=3,
        ),
        sleep=sleeps.append,
        monotonic=lambda: 0,
        random_value=lambda: 1,
    )

    assert result == "ok"
    assert sleeps == [pytest.approx(2.4), 3]
