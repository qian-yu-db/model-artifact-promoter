from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)


def test_promotion_error_serializes_stable_workflow_fields():
    error = PromotionError(
        code=PromotionErrorCode.REGISTRATION_TIMEOUT,
        phase=PromotionPhase.REGISTRATION,
        message="version did not become ready",
        retryable=True,
        resources=PartialResources(
            destination_run_id="run-1",
            destination_model_name="prod.ml.churn",
            destination_model_version="7",
        ),
    )
    assert error.to_dict() == {
        "code": "registration_timeout",
        "phase": "registration",
        "message": "version did not become ready",
        "retryable": True,
        "resources": {
            "source_workspace_id": None,
            "source_model_name": None,
            "source_model_version": None,
            "source_run_id": None,
            "destination_workspace_id": None,
            "destination_experiment_id": None,
            "destination_run_id": "run-1",
            "destination_model_name": "prod.ml.churn",
            "destination_model_version": "7",
            "transfer_dir": None,
        },
    }
