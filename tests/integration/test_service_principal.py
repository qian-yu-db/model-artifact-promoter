import pytest

from model_artifact_promoter import MetadataSelection


@pytest.mark.databricks
@pytest.mark.service_principal
def test_service_principal_promotes_ready_version(sp_live_fixture):
    result = sp_live_fixture.promote(metadata=MetadataSelection.essential())
    version = sp_live_fixture.destination.mlflow_client.get_model_version(
        result.destination.model_name,
        result.destination.model_version,
    )
    assert version.status == "READY"
