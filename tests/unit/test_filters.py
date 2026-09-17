import pytest

from model_artifact_promoter.filters import mlflow_filter_literal


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("prod.ml.customer's_churn", '"prod.ml.customer\'s_churn"'),
        (r"prod.ml.customer\churn", r"'prod.ml.customer\churn'"),
    ],
)
def test_mlflow_filter_literal_preserves_supported_name_characters(value, expected):
    assert mlflow_filter_literal(value) == expected


def test_mlflow_filter_literal_rejects_values_with_both_quote_styles():
    with pytest.raises(ValueError, match="both single and double quotes"):
        mlflow_filter_literal("prod.ml.customer's_\"churn\"")
