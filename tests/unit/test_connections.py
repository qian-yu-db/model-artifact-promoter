from unittest.mock import MagicMock, patch

import pytest

from model_artifact_promoter.connections import WorkspaceConnection


def test_profile_connection_configures_both_clients_explicitly():
    with patch("model_artifact_promoter.connections.MlflowClient") as mlflow_cls, patch(
        "model_artifact_promoter.connections.WorkspaceClient"
    ) as workspace_cls:
        connection = WorkspaceConnection.from_profile("source-sp")
    mlflow_cls.assert_called_once_with(
        tracking_uri="databricks://source-sp",
        registry_uri="databricks-uc://source-sp",
    )
    workspace_cls.assert_called_once_with(profile="source-sp")
    assert connection.profile == "source-sp"


def test_blank_profile_is_rejected_and_explicit_default_is_allowed():
    with pytest.raises(ValueError, match="profile"):
        WorkspaceConnection.from_profile(" ")
    with patch("model_artifact_promoter.connections.MlflowClient"), patch(
        "model_artifact_promoter.connections.WorkspaceClient"
    ):
        assert WorkspaceConnection.from_profile("DEFAULT").profile == "DEFAULT"


def test_injected_clients_require_explicit_tracking_uri():
    client = MagicMock()
    client.tracking_uri = " "
    with pytest.raises(ValueError, match="tracking_uri"):
        WorkspaceConnection.from_clients(client, MagicMock())


def test_injected_clients_reject_detectable_public_host_mismatch():
    client = MagicMock()
    client.tracking_uri = "https://source.example"
    workspace = MagicMock()
    workspace.config.host = "https://destination.example"
    with pytest.raises(ValueError, match="host"):
        WorkspaceConnection.from_clients(client, workspace)
