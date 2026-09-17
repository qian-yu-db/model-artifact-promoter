from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from databricks.sdk.errors import NotFound

from model_artifact_promoter.errors import PromotionError, PromotionErrorCode, PromotionPhase
from model_artifact_promoter.models import PromotionRequest
from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.preflight import run_preflight
from model_artifact_promoter.retry import RetryPolicy
from tests.unit.fakes import (
    mlflow_http_error,
    mlflow_not_found_error,
    resource_already_exists_error,
)


@pytest.fixture
def promotion_request():
    return PromotionRequest(
        source_model_name="dev.ml.churn",
        source_model_version=5,
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
    )


@pytest.fixture
def connections():
    source = WorkspaceConnection(MagicMock(), MagicMock())
    destination = WorkspaceConnection(MagicMock(), MagicMock())
    for workspace_id, host, connection in (
        (11, "https://source.example", source),
        (22, "https://destination.example", destination),
    ):
        connection.workspace_client.current_user.me.return_value = SimpleNamespace(
            user_name="test@example.com"
        )
        connection.workspace_client.get_workspace_id.return_value = workspace_id
        connection.workspace_client.config.host = host
        connection.mlflow_client.search_experiments.return_value = []
    source.mlflow_client.get_registered_model.return_value = SimpleNamespace(
        name="dev.ml.churn"
    )
    destination.mlflow_client.search_model_versions.return_value = []
    return SimpleNamespace(source=source, destination=destination)


def test_missing_experiment_is_created_after_namespace_validation(promotion_request, connections):
    connections.destination.mlflow_client.get_experiment_by_name.return_value = None
    connections.destination.mlflow_client.create_experiment.return_value = "exp-22"
    context = run_preflight(promotion_request, connections.source, connections.destination)
    connections.destination.workspace_client.catalogs.get.assert_called_once_with("prod")
    connections.destination.workspace_client.schemas.get.assert_called_once_with("prod.ml")
    connections.destination.workspace_client.workspace.mkdirs.assert_called_once_with("/Users/team")
    assert context.destination_experiment_id == "exp-22"


def test_root_experiment_is_created_without_parent_directory(connections):
    request = PromotionRequest(
        source_model_name="dev.ml.churn",
        source_model_version=5,
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/promotions",
    )
    connections.destination.mlflow_client.get_experiment_by_name.return_value = None
    connections.destination.mlflow_client.create_experiment.return_value = "exp-root"

    context = run_preflight(request, connections.source, connections.destination)

    connections.destination.workspace_client.workspace.mkdirs.assert_not_called()
    assert context.destination_experiment_id == "exp-root"


def test_existing_experiment_is_reused(promotion_request, connections):
    connections.destination.mlflow_client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="existing-exp"
    )
    context = run_preflight(promotion_request, connections.source, connections.destination)
    assert context.destination_experiment_id == "existing-exp"
    connections.destination.mlflow_client.create_experiment.assert_not_called()


def test_missing_schema_is_structured_error(promotion_request, connections):
    connections.destination.workspace_client.schemas.get.side_effect = NotFound("missing")
    with pytest.raises(PromotionError) as raised:
        run_preflight(promotion_request, connections.source, connections.destination)
    assert raised.value.code is PromotionErrorCode.DESTINATION_NAMESPACE_NOT_FOUND
    assert raised.value.phase is PromotionPhase.PREFLIGHT
    connections.destination.mlflow_client.create_experiment.assert_not_called()


def test_experiment_create_race_is_reread(promotion_request, connections):
    client = connections.destination.mlflow_client
    client.get_experiment_by_name.side_effect = [None, SimpleNamespace(experiment_id="winner")]
    client.create_experiment.side_effect = resource_already_exists_error()
    assert run_preflight(promotion_request, connections.source, connections.destination).destination_experiment_id == "winner"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (mlflow_http_error(401), PromotionErrorCode.AUTHENTICATION_FAILED),
        (mlflow_http_error(403), PromotionErrorCode.PERMISSION_DENIED),
        (mlflow_not_found_error(), PromotionErrorCode.SOURCE_NOT_FOUND),
    ],
)
def test_source_registry_errors_are_mapped(promotion_request, connections, error, code):
    connections.source.mlflow_client.get_registered_model.side_effect = error
    with pytest.raises(PromotionError) as raised:
        run_preflight(promotion_request, connections.source, connections.destination)
    assert raised.value.code is code
    assert raised.value.phase is PromotionPhase.PREFLIGHT


def test_destination_version_probe_uses_exact_model_name(promotion_request, connections):
    connections.destination.mlflow_client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="existing-exp"
    )
    run_preflight(promotion_request, connections.source, connections.destination)
    connections.destination.mlflow_client.search_model_versions.assert_called_once_with(
        "name = 'prod.ml.churn'"
    )


@pytest.mark.parametrize(
    ("model_name", "expected_filter"),
    [
        ("prod.ml.customer's_churn", 'name = "prod.ml.customer\'s_churn"'),
        (r"prod.ml.customer\churn", r"name = 'prod.ml.customer\churn'"),
    ],
)
def test_destination_version_probe_uses_a_grammar_safe_literal(
    promotion_request, connections, model_name, expected_filter
):
    request = promotion_request.__class__(
        source_model_name=promotion_request.source_model_name,
        source_model_version=promotion_request.source_model_version,
        destination_model_name=model_name,
        destination_experiment_name=promotion_request.destination_experiment_name,
    )
    connections.destination.mlflow_client.get_experiment_by_name.return_value = (
        SimpleNamespace(experiment_id="existing-exp")
    )

    run_preflight(request, connections.source, connections.destination)

    connections.destination.mlflow_client.search_model_versions.assert_called_once_with(
        expected_filter
    )


def test_transient_preflight_read_is_retried(promotion_request, connections):
    connections.source.mlflow_client.get_registered_model.side_effect = [
        requests.ConnectionError("temporary source read failure"),
        SimpleNamespace(name=promotion_request.source_model_name),
    ]
    connections.destination.mlflow_client.get_experiment_by_name.return_value = (
        SimpleNamespace(experiment_id="existing-exp")
    )

    context = run_preflight(
        promotion_request,
        connections.source,
        connections.destination,
        sleep=lambda delay: None,
    )

    assert context.destination_experiment_id == "existing-exp"
    assert connections.source.mlflow_client.get_registered_model.call_count == 2


def test_ambiguous_experiment_create_is_reconciled_without_second_create(
    promotion_request, connections
):
    client = connections.destination.mlflow_client
    client.get_experiment_by_name.side_effect = [
        None,
        SimpleNamespace(experiment_id="created-exp"),
    ]
    client.create_experiment.side_effect = requests.ConnectionError(
        "create response lost"
    )

    context = run_preflight(
        promotion_request,
        connections.source,
        connections.destination,
        retry_policy=RetryPolicy(max_attempts=1, max_elapsed_seconds=10),
        sleep=lambda delay: None,
    )

    assert context.destination_experiment_id == "created-exp"
    client.create_experiment.assert_called_once()
