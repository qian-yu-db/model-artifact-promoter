from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from model_artifact_promoter.connections import WorkspaceConnection
from model_artifact_promoter.manifest import create_bundle
from model_artifact_promoter.metadata import SelectedMetadata
from model_artifact_promoter.models import PromotionRequest, SourceReference
from model_artifact_promoter.preflight import WorkspaceIdentity


@pytest.fixture
def source_reference():
    return SourceReference(
        workspace_id=11,
        host="https://source.example",
        model_name="dev.ml.churn",
        model_version="5",
        run_id="run-5",
    )


@pytest.fixture
def selected_metadata():
    return SelectedMetadata(
        params={},
        metrics={},
        run_tags={},
        model_version_tags={},
        registered_model_description="Churn model",
        model_version_description="Candidate",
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
def source_identity():
    return WorkspaceIdentity(workspace_id=11, host="https://source.example")


@pytest.fixture
def source_connection():
    return WorkspaceConnection(MagicMock(), MagicMock())


@pytest.fixture
def destination_connection():
    return WorkspaceConnection(MagicMock(), MagicMock())


@pytest.fixture
def connections(source_connection, destination_connection):
    return SimpleNamespace(source=source_connection, destination=destination_connection)


@pytest.fixture
def bundle(tmp_path, source_reference, selected_metadata):
    source_dir = tmp_path / "source-model"
    source_dir.mkdir()
    source_dir.joinpath("MLmodel").write_text(
        "flavors:\n  python_function:\n    loader_module: mlflow.pyfunc\n",
        encoding="utf-8",
    )
    source_dir.joinpath("weights.bin").write_bytes(b"weights")
    return create_bundle(
        source_dir=source_dir,
        bundle_root=tmp_path / "bundle",
        source=source_reference,
        source_artifact_uri="dbfs:/model/artifacts",
        destination_model_name="prod.ml.churn",
        destination_experiment_name="/Users/team/promotions",
        metadata=selected_metadata,
        package_version="0.1.0",
        created_at="2026-09-15T12:00:00+00:00",
    )
