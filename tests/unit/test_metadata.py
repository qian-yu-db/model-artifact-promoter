"""Regression coverage for metadata selection and destination verification."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mlflow.entities import Metric

from model_artifact_promoter.metadata import (
    MetricRecord,
    SelectedMetadata,
    assert_run_metadata_matches,
    select_metadata,
)
from model_artifact_promoter.models import MetadataSelection
from model_artifact_promoter.provenance import PARAM_REGISTRATION_CREATE_OWNER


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
    """Regression: an allowlist must not copy unrelated metadata or lose metric points."""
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
    """Regression: essential mode must not unexpectedly replicate run metadata."""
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
    """Regression: a requested key must never disappear silently during selection."""
    run, registered_model, model_version = source_entities()

    with pytest.raises(KeyError, match="missing_param"):
        select_metadata(
            MagicMock(),
            run,
            registered_model,
            model_version,
            MetadataSelection.allowlisted(parameter_keys=("missing_param",)),
        )


def test_all_user_defined_filters_protected_tags_and_fetches_every_history():
    """Regression: bulk selection must exclude only reserved tags and retain all metrics."""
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
    assert selected.model_version_tags == {"ticket": "CHG-7"}
    assert client.get_metric_history.call_count == 2


def test_chained_promotion_excludes_internal_registration_owner_parameter():
    client = MagicMock()
    run, registered_model, model_version = source_entities()
    run.data.params[PARAM_REGISTRATION_CREATE_OWNER] = "prior-owner-token"

    selected = select_metadata(
        client,
        run,
        registered_model,
        model_version,
        MetadataSelection.all_user_defined(),
    )

    assert PARAM_REGISTRATION_CREATE_OWNER not in selected.params


def test_internal_registration_owner_parameter_cannot_be_allowlisted():
    run, registered_model, model_version = source_entities()
    run.data.params[PARAM_REGISTRATION_CREATE_OWNER] = "prior-owner-token"

    with pytest.raises(ValueError, match="protected parameter"):
        select_metadata(
            MagicMock(),
            run,
            registered_model,
            model_version,
            MetadataSelection.allowlisted(
                parameter_keys=(PARAM_REGISTRATION_CREATE_OWNER,)
            ),
        )


def test_allowlisted_histories_are_sorted_and_keep_duplicate_points():
    """Regression: history sorting must not deduplicate equal metric observations."""
    client = MagicMock()
    client.get_metric_history.return_value = [
        Metric("accuracy", 0.9, 2000, 1),
        Metric("accuracy", 0.8, 1000, 0),
        Metric("accuracy", 0.8, 1000, 0),
    ]
    run, registered_model, model_version = source_entities()

    selected = select_metadata(
        client,
        run,
        registered_model,
        model_version,
        MetadataSelection.allowlisted(metric_keys=("accuracy",)),
    )

    assert selected.metrics["accuracy"] == (
        MetricRecord("accuracy", 0.8, 1000, 0),
        MetricRecord("accuracy", 0.8, 1000, 0),
        MetricRecord("accuracy", 0.9, 2000, 1),
    )


def test_allowlisted_protected_tag_is_rejected_instead_of_silently_omitted():
    """Regression: a caller-selected reserved tag must produce an explicit failure."""
    run, registered_model, model_version = source_entities()

    with pytest.raises(ValueError, match="protected run tag"):
        select_metadata(
            MagicMock(),
            run,
            registered_model,
            model_version,
            MetadataSelection.allowlisted(run_tag_keys=("mlflow.runName",)),
        )


def test_metadata_match_requires_selected_values_and_every_history_point():
    """Regression: verification must detect an omitted duplicate history point."""
    expected = SelectedMetadata(
        params={"max_depth": "4"},
        metrics={
            "accuracy": (
                MetricRecord("accuracy", 0.8, 1000, 0),
                MetricRecord("accuracy", 0.8, 1000, 0),
            )
        },
        run_tags={"team": "risk"},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Approved candidate",
    )
    destination_run = SimpleNamespace(
        info=SimpleNamespace(run_id="dst-run"),
        data=SimpleNamespace(params={"max_depth": "4"}, tags={"team": "risk"}),
    )
    client = MagicMock()
    client.get_metric_history.return_value = [Metric("accuracy", 0.8, 1000, 0)]

    with pytest.raises(AssertionError, match="metric history"):
        assert_run_metadata_matches(client, destination_run, expected)


def test_metadata_match_accepts_exact_selected_values_and_complete_history():
    """Regression: verification accepts exactly the selected data despite provenance tags."""
    expected = SelectedMetadata(
        params={"max_depth": "4"},
        metrics={"accuracy": (MetricRecord("accuracy", 0.9, 2000, 1),)},
        run_tags={"team": "risk"},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Approved candidate",
    )
    destination_run = SimpleNamespace(
        info=SimpleNamespace(run_id="dst-run"),
        data=SimpleNamespace(
            params={"max_depth": "4"},
            tags={"team": "risk", "model_artifact_promoter.attempt_id": "attempt-1"},
        ),
    )
    client = MagicMock()
    client.get_metric_history.return_value = [Metric("accuracy", 0.9, 2000, 1)]

    assert_run_metadata_matches(client, destination_run, expected)
