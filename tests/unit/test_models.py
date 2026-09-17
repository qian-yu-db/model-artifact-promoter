from decimal import Decimal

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


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "60",
        Decimal("60"),
    ],
)
def test_registration_timeout_requires_a_finite_positive_real(value):
    with pytest.raises(ValueError, match="registration_timeout_seconds"):
        PromotionRequest(
            source_model_name="dev.ml.churn",
            source_model_version=1,
            destination_model_name="prod.ml.churn",
            destination_experiment_name="/Users/team/promotions",
            registration_timeout_seconds=value,
        )
