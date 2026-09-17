from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from model_artifact_promoter import PromotionRequest
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from tests.integration import conftest as harness


SESSION_SUFFIX = "20260916010101deadbeef"


def _config(source_profile="source-profile", destination_profile="destination-profile"):
    return harness.LiveConfig(
        source_profile=source_profile,
        destination_profile=destination_profile,
        source_namespace="source_catalog.source_schema",
        destination_namespace="destination_catalog.destination_schema",
        destination_experiment_root="/Shared/promotions",
        suffix=f"{SESSION_SUFFIX}_case_abcdef",
    )


def _live_fixture():
    config = _config()
    source = SimpleNamespace(
        mlflow_client=MagicMock(), workspace_client=MagicMock()
    )
    destination = SimpleNamespace(
        mlflow_client=MagicMock(), workspace_client=MagicMock()
    )
    connections = harness.LiveConnections(source=source, destination=destination)
    owned = harness.OwnedResources(SESSION_SUFFIX, connections)
    request = PromotionRequest(
        source_model_name=config.source_model_name,
        source_model_version="1",
        destination_model_name=config.destination_model_name,
        destination_experiment_name=config.destination_experiment_name,
    )
    fixture = harness.LiveFixture(
        config=config,
        source=source,
        destination=destination,
        owned=owned,
        model=MagicMock(),
        source_run_id="source-run",
        source_model_version="1",
        request=request,
    )
    return fixture, owned, destination.mlflow_client


def _registration_error(**resources):
    return PromotionError(
        code=PromotionErrorCode.REGISTRATION_FAILED,
        phase=PromotionPhase.REGISTRATION,
        message="partial registration failure",
        retryable=False,
        resources=PartialResources(**resources),
    )


def test_partial_failure_recovers_missing_experiment_and_run_ids_by_exact_name():
    fixture, owned, client = _live_fixture()
    client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="recovered-experiment"
    )
    client.search_runs.return_value = [
        SimpleNamespace(info=SimpleNamespace(run_id="recovered-run"))
    ]
    client.get_registered_model.return_value = None

    fixture._record_partial(_registration_error(), fixture.request)

    assert owned.experiment_ids["destination"] == {
        "recovered-experiment": fixture.request.destination_experiment_name
    }
    assert owned.run_ids["destination"] == {
        "recovered-run": fixture.request.destination_experiment_name
    }
    client.get_experiment_by_name.assert_called_once_with(
        fixture.request.destination_experiment_name
    )
    client.search_runs.assert_called_once_with(
        experiment_ids=["recovered-experiment"]
    )


def test_partial_failure_ignores_error_ids_and_records_only_exact_lookup_results():
    fixture, owned, client = _live_fixture()
    client.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="exact-experiment"
    )
    client.search_runs.return_value = [
        SimpleNamespace(info=SimpleNamespace(run_id="exact-experiment-run"))
    ]
    client.get_registered_model.return_value = SimpleNamespace(
        name=fixture.request.destination_model_name
    )
    client.search_model_versions.return_value = [
        SimpleNamespace(version="3", run_id="version-run")
    ]
    error = _registration_error(
        destination_experiment_id="foreign-error-experiment",
        destination_run_id="foreign-error-run",
        destination_model_version="999",
    )

    fixture._record_partial(error, fixture.request)

    assert owned.model_names["destination"] == {
        fixture.request.destination_model_name
    }
    assert owned.model_versions["destination"] == {
        (fixture.request.destination_model_name, "3")
    }
    assert owned.run_ids["destination"] == {
        "exact-experiment-run": fixture.request.destination_experiment_name,
        "version-run": fixture.request.destination_model_name,
    }
    assert owned.experiment_ids["destination"] == {
        "exact-experiment": fixture.request.destination_experiment_name
    }
    client.get_registered_model.assert_called_once_with(
        fixture.request.destination_model_name
    )
    assert client.search_model_versions.call_args.kwargs["filter_string"] == (
        f"name = '{fixture.request.destination_model_name}'"
    )


@pytest.mark.parametrize(
    ("kind", "source_profile", "destination_profile"),
    [
        ("user-profile", "source-profile", "destination-profile"),
        ("service-principal", "source-sp-profile", "destination-sp-profile"),
    ],
)
def test_connection_paths_reject_profiles_for_the_same_workspace(
    monkeypatch, kind, source_profile, destination_profile
):
    source = SimpleNamespace(workspace_client=MagicMock())
    destination = SimpleNamespace(workspace_client=MagicMock())
    source.workspace_client.get_workspace_id.return_value = 123
    destination.workspace_client.get_workspace_id.return_value = 123
    constructor = MagicMock(side_effect=[source, destination])
    monkeypatch.setattr(harness.WorkspaceConnection, "from_profile", constructor)

    with pytest.raises(pytest.fail.Exception, match="different workspaces"):
        harness._live_connections_from_profiles(
            _config(source_profile, destination_profile), kind=kind
        )

    assert constructor.call_args_list == [
        ((source_profile,),),
        ((destination_profile,),),
    ]


@pytest.mark.parametrize(
    ("kind", "source_profile", "destination_profile"),
    [
        ("user-profile", "source-profile", "destination-profile"),
        ("service-principal", "source-sp-profile", "destination-sp-profile"),
    ],
)
def test_connection_paths_accept_profiles_for_different_workspaces(
    monkeypatch, kind, source_profile, destination_profile
):
    source = SimpleNamespace(workspace_client=MagicMock())
    destination = SimpleNamespace(workspace_client=MagicMock())
    source.workspace_client.get_workspace_id.return_value = 123
    destination.workspace_client.get_workspace_id.return_value = 456
    monkeypatch.setattr(
        harness.WorkspaceConnection,
        "from_profile",
        MagicMock(side_effect=[source, destination]),
    )

    connections = harness._live_connections_from_profiles(
        _config(source_profile, destination_profile), kind=kind
    )

    assert connections == harness.LiveConnections(source, destination)
    source.workspace_client.get_workspace_id.assert_called_once_with()
    destination.workspace_client.get_workspace_id.assert_called_once_with()
