import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
import shutil

import pytest

import model_artifact_promoter.promotion as promotion_module
from model_artifact_promoter.destination import DestinationRun
from model_artifact_promoter.errors import (
    PartialResources,
    PromotionError,
    PromotionErrorCode,
    PromotionPhase,
)
from model_artifact_promoter.models import PriorAttempt, PromotionDisposition
from model_artifact_promoter.preflight import PreflightContext, WorkspaceIdentity
from model_artifact_promoter.promotion import promote_model_version
from model_artifact_promoter.reconcile import (
    ReconciliationAction,
    ReconciliationDecision,
)
from model_artifact_promoter.registration import RegisteredDestination
from model_artifact_promoter.source import ResolvedSource


@dataclass
class RuntimeFakes:
    bundle: object
    source_reference: object
    selected_metadata: object
    decision: ReconciliationDecision = field(
        default_factory=lambda: ReconciliationDecision(
            action=ReconciliationAction.START_NEW
        )
    )
    calls: list[str] = field(default_factory=list)
    created_run_count: int = 0
    created_version_count: int = 0
    create_bundle_kwargs: dict = field(default_factory=dict)
    last_bundle_root: Path | None = None
    raise_from_bundle: Exception | None = None
    raise_from_resolve: Exception | None = None
    raise_from_verify_run: Exception | None = None
    raise_from_register: Exception | None = None
    verified_run_experiment_id: str = "dst-exp"
    verified_run_forced: bool = False
    finalized_stale_run_ids: tuple[str, ...] | None = None

    @property
    def implicit_directory_exists_after_return(self):
        return self.last_bundle_root is not None and self.last_bundle_root.exists()

    def with_manifest_identity(self, action, *, run_id=None, model_version=None):
        return ReconciliationDecision(
            action=action,
            run_id=run_id,
            model_version=model_version,
            attempt_id="attempt-1",
            manifest_sha256=self.bundle.manifest_sha256,
            manifest_schema_version=self.bundle.manifest.schema_version,
            manifest_package_version=self.bundle.manifest.package_version,
            manifest_created_at=self.bundle.manifest.created_at,
        )

    def install(self, monkeypatch):
        source_identity = WorkspaceIdentity(11, "https://source.example")
        destination_identity = WorkspaceIdentity(22, "https://destination.example")
        preflight = PreflightContext(
            source_identity=source_identity,
            destination_identity=destination_identity,
            destination_catalog="prod",
            destination_schema="ml",
            destination_experiment_id="dst-exp",
        )
        resolved = ResolvedSource(
            reference=self.source_reference,
            artifact_uri=str(self.bundle.manifest.source["artifact_uri"]),
            metadata=self.selected_metadata,
        )

        monkeypatch.setattr(promotion_module, "run_preflight", lambda *args: preflight)
        def fake_resolve(*args):
            if self.raise_from_resolve is not None:
                raise self.raise_from_resolve
            return resolved

        monkeypatch.setattr(promotion_module, "resolve_source", fake_resolve)
        monkeypatch.setattr(
            promotion_module,
            "compute_promotion_id",
            lambda *args: self.bundle.manifest.promotion_id,
        )
        monkeypatch.setattr(
            promotion_module,
            "decide_reconciliation",
            self.decide_reconciliation,
        )
        monkeypatch.setattr(promotion_module, "download_source_artifact", self.download)

        def fake_create_bundle(**kwargs):
            self.calls.append("create_bundle")
            if self.raise_from_bundle is not None:
                raise self.raise_from_bundle
            self.create_bundle_kwargs = kwargs
            root = Path(kwargs["bundle_root"])
            model_dir = root / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            self.last_bundle_root = root
            return dataclasses.replace(self.bundle, root=root, model_dir=model_dir)

        monkeypatch.setattr(promotion_module, "create_bundle", fake_create_bundle)
        monkeypatch.setattr(
            promotion_module,
            "installed_package_version",
            lambda: self.bundle.manifest.package_version,
        )

        def fake_write(**kwargs):
            self.calls.append("write_destination_run")
            self.created_run_count += 1
            return DestinationRun("dst-exp", "dst-run", "attempt-1")

        def fake_verify_run(**kwargs):
            self.calls.append("verify_destination_run")
            if self.raise_from_verify_run is not None:
                raise self.raise_from_verify_run
            return DestinationRun(
                self.verified_run_experiment_id,
                "dst-run",
                "attempt-1",
                forced=self.verified_run_forced,
            )

        def fake_register(**kwargs):
            self.calls.append("register_and_verify")
            if self.raise_from_register is not None:
                raise self.raise_from_register
            self.created_version_count += 1
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        def fake_resume(**kwargs):
            self.calls.append("resume_and_verify")
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        def fake_reuse(**kwargs):
            self.calls.append("verify_existing_ready_version")
            return RegisteredDestination("prod.ml.churn", "7", "dst-run")

        monkeypatch.setattr(promotion_module, "write_destination_run", fake_write)
        monkeypatch.setattr(promotion_module, "verify_destination_run", fake_verify_run)
        monkeypatch.setattr(
            promotion_module, "ensure_registered_model", lambda **kwargs: None
        )
        monkeypatch.setattr(promotion_module, "register_and_verify", fake_register)
        monkeypatch.setattr(promotion_module, "resume_and_verify", fake_resume)
        monkeypatch.setattr(
            promotion_module, "verify_existing_ready_version", fake_reuse
        )
        monkeypatch.setattr(
            promotion_module,
            "finalize_stale_running_runs",
            self.finalize_stale_running_runs,
        )

    def decide_reconciliation(self, **kwargs):
        self.calls.append("decide_reconciliation")
        return self.decision

    def download(self, *args, **kwargs):
        self.calls.append("download_source_artifact")
        return self.bundle.model_dir

    def finalize_stale_running_runs(self, connection, stale_run_ids):
        self.calls.append("finalize_stale_running_runs")
        self.finalized_stale_run_ids = tuple(stale_run_ids)


@pytest.fixture
def runtime_fakes(bundle, source_reference, selected_metadata):
    return RuntimeFakes(bundle, source_reference, selected_metadata)


def test_new_promotion_creates_one_run_and_version(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.disposition is PromotionDisposition.CREATED
    assert runtime_fakes.created_run_count == 1
    assert runtime_fakes.created_version_count == 1


def test_reconciliation_happens_before_bundle_creation(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert runtime_fakes.calls.index("decide_reconciliation") < (
        runtime_fakes.calls.index("create_bundle")
    )


def test_ready_promotion_is_verified_and_reused(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        ReconciliationAction.REUSE_READY,
        run_id="dst-run",
        model_version="7",
    )
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.disposition is PromotionDisposition.REUSED
    assert runtime_fakes.created_run_count == 0
    assert runtime_fakes.created_version_count == 0
    assert "verify_existing_ready_version" in runtime_fakes.calls
    assert runtime_fakes.calls.index("verify_destination_run") < (
        runtime_fakes.calls.index("verify_existing_ready_version")
    )


def test_reconciliation_logs_known_attempt_run_and_version_ids(
    monkeypatch, promotion_request, connections, runtime_fakes, caplog
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        ReconciliationAction.REUSE_READY,
        run_id="dst-run",
        model_version="7",
    )
    runtime_fakes.install(monkeypatch)

    with caplog.at_level("INFO"):
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert "attempt-1" in caplog.text
    assert "dst-run" in caplog.text
    assert "model_version=7" in caplog.text


@pytest.mark.parametrize(
    ("action", "required_call", "created_versions"),
    [
        (ReconciliationAction.RESUME_PENDING, "resume_and_verify", 0),
        (ReconciliationAction.RESUME_RUN, "verify_destination_run", 1),
    ],
)
def test_resume_branches(
    monkeypatch,
    promotion_request,
    connections,
    runtime_fakes,
    action,
    required_call,
    created_versions,
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        action,
        run_id="dst-run",
        model_version=(
            "7" if action is ReconciliationAction.RESUME_PENDING else None
        ),
    )
    runtime_fakes.install(monkeypatch)
    promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert required_call in runtime_fakes.calls
    assert runtime_fakes.created_version_count == created_versions
    if action is ReconciliationAction.RESUME_PENDING:
        assert runtime_fakes.calls.index("verify_destination_run") < (
            runtime_fakes.calls.index("resume_and_verify")
        )


@pytest.mark.parametrize(
    "action", [ReconciliationAction.REUSE_READY, ReconciliationAction.RESUME_PENDING]
)
def test_reconciled_version_run_must_belong_to_preflight_experiment(
    monkeypatch,
    promotion_request,
    connections,
    runtime_fakes,
    action,
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        action,
        run_id="dst-run",
        model_version="7",
    )
    runtime_fakes.verified_run_experiment_id = "other-exp"
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    assert "resume_and_verify" not in runtime_fakes.calls
    assert "verify_existing_ready_version" not in runtime_fakes.calls


def test_ready_reuse_stops_when_destination_run_verification_fails(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = runtime_fakes.with_manifest_identity(
        ReconciliationAction.REUSE_READY,
        run_id="dst-run",
        model_version="7",
    )
    runtime_fakes.raise_from_verify_run = PromotionError(
        code=PromotionErrorCode.DESTINATION_CONFLICT,
        phase=PromotionPhase.VERIFICATION,
        message="destination run metadata is corrupt",
        retryable=False,
        resources=PartialResources(destination_run_id="dst-run"),
    )
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    assert "verify_existing_ready_version" not in runtime_fakes.calls


def test_configured_transfer_directory_is_retained(
    monkeypatch, promotion_request, connections, runtime_fakes, tmp_path
):
    runtime_fakes.install(monkeypatch)
    configured = dataclasses.replace(promotion_request, transfer_dir=tmp_path)
    result = promote_model_version(
        configured,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.transfer_dir.parent == tmp_path
    assert result.transfer_dir.exists()


def test_existing_retained_bundle_is_loaded_without_source_download(
    monkeypatch, promotion_request, connections, runtime_fakes, tmp_path
):
    runtime_fakes.install(monkeypatch)
    configured = dataclasses.replace(promotion_request, transfer_dir=tmp_path)
    retained_root = tmp_path / runtime_fakes.bundle.manifest.promotion_id
    shutil.copytree(runtime_fakes.bundle.root, retained_root)

    result = promote_model_version(
        configured,
        source=connections.source,
        destination=connections.destination,
    )

    assert result.transfer_dir == retained_root
    assert "download_source_artifact" not in runtime_fakes.calls
    assert "create_bundle" not in runtime_fakes.calls


def test_implicit_temporary_directory_is_removed(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    result = promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.transfer_dir is None
    assert runtime_fakes.implicit_directory_exists_after_return is False


def test_prior_attempts_are_returned(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.decision,
        prior_attempts=(
            PriorAttempt("old", "old-run", "3", "FAILED_REGISTRATION"),
        ),
    )
    result = promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert result.prior_attempts[0].run_id == "old-run"


def test_retry_reuses_remote_manifest_identity(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.decision,
        manifest_sha256=runtime_fakes.bundle.manifest_sha256,
        manifest_schema_version=runtime_fakes.bundle.manifest.schema_version,
        manifest_package_version=runtime_fakes.bundle.manifest.package_version,
        manifest_created_at=runtime_fakes.bundle.manifest.created_at,
    )
    runtime_fakes.install(monkeypatch)
    promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )
    assert (
        runtime_fakes.create_bundle_kwargs["package_version"]
        == runtime_fakes.bundle.manifest.package_version
    )
    assert (
        runtime_fakes.create_bundle_kwargs["created_at"]
        == runtime_fakes.bundle.manifest.created_at
    )


def test_unsupported_reconciliation_schema_is_rejected_before_download(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.with_manifest_identity(ReconciliationAction.START_NEW),
        manifest_schema_version=2,
        stale_run_ids=("stale-run",),
    )
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    assert "download_source_artifact" not in runtime_fakes.calls
    assert "finalize_stale_running_runs" not in runtime_fakes.calls


def test_remote_manifest_mismatch_prevents_destination_mutation(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.with_manifest_identity(ReconciliationAction.START_NEW),
        manifest_sha256="0" * 64,
        stale_run_ids=("stale-run",),
    )
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    assert "finalize_stale_running_runs" not in runtime_fakes.calls
    assert runtime_fakes.created_run_count == 0
    assert runtime_fakes.created_version_count == 0


def test_bundle_conflict_does_not_finalize_stale_runs(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.with_manifest_identity(ReconciliationAction.START_NEW),
        stale_run_ids=("stale-run",),
    )
    runtime_fakes.selected_metadata = dataclasses.replace(
        runtime_fakes.selected_metadata,
        params={"changed": "metadata"},
    )
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.DESTINATION_CONFLICT
    assert "finalize_stale_running_runs" not in runtime_fakes.calls
    assert runtime_fakes.created_run_count == 0


def test_valid_start_new_finalizes_stale_runs_immediately_before_run_creation(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.decision = dataclasses.replace(
        runtime_fakes.with_manifest_identity(ReconciliationAction.START_NEW),
        stale_run_ids=("stale-run",),
    )
    runtime_fakes.install(monkeypatch)

    promote_model_version(
        promotion_request,
        source=connections.source,
        destination=connections.destination,
    )

    finalization_index = runtime_fakes.calls.index("finalize_stale_running_runs")
    assert runtime_fakes.finalized_stale_run_ids == ("stale-run",)
    assert runtime_fakes.calls[finalization_index + 1] == "write_destination_run"


def test_structured_error_is_preserved(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    expected = PromotionError(
        code=PromotionErrorCode.CHECKSUM_MISMATCH,
        phase=PromotionPhase.VERIFICATION,
        message="mismatch",
        retryable=False,
        resources=PartialResources(
            destination_run_id="component-run",
            transfer_dir=runtime_fakes.bundle.root,
        ),
    )
    runtime_fakes.raise_from_bundle = expected
    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )
    assert raised.value is expected
    assert raised.value.resources.source_workspace_id == 11
    assert raised.value.resources.destination_workspace_id == 22
    assert raised.value.resources.destination_experiment_id == "dst-exp"
    assert raised.value.resources.destination_run_id == "component-run"
    assert raised.value.resources.transfer_dir is None


def test_source_error_is_enriched_with_preflight_destination_resources(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.raise_from_resolve = PromotionError(
        code=PromotionErrorCode.SOURCE_NOT_FOUND,
        phase=PromotionPhase.SOURCE_READ,
        message="source disappeared",
        retryable=False,
    )
    runtime_fakes.install(monkeypatch)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.resources.destination_workspace_id == 22
    assert raised.value.resources.destination_experiment_id == "dst-exp"


def _install_failing_implicit_cleanup(monkeypatch, tmp_path):
    real_factory = promotion_module.tempfile.TemporaryDirectory

    class FailingCleanupDirectory:
        def __init__(self, **kwargs):
            self._delegate = real_factory(dir=tmp_path, **kwargs)
            self.name = self._delegate.name

        def cleanup(self):
            self._delegate.cleanup()
            raise OSError("temporary cleanup failed")

    def factory(*args, **kwargs):
        if kwargs.get("prefix") == "model-artifact-promoter-":
            return FailingCleanupDirectory(**kwargs)
        return real_factory(*args, **kwargs)

    monkeypatch.setattr(promotion_module.tempfile, "TemporaryDirectory", factory)


def test_cleanup_failure_after_success_is_structured(
    monkeypatch, promotion_request, connections, runtime_fakes, tmp_path
):
    runtime_fakes.install(monkeypatch)
    _install_failing_implicit_cleanup(monkeypatch, tmp_path)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value.code is PromotionErrorCode.UNEXPECTED_ERROR
    assert raised.value.resources.destination_run_id == "dst-run"
    assert raised.value.resources.destination_model_version == "7"
    assert raised.value.resources.transfer_dir is None


def test_cleanup_failure_does_not_mask_existing_structured_failure(
    monkeypatch, promotion_request, connections, runtime_fakes, tmp_path
):
    expected = PromotionError(
        code=PromotionErrorCode.CHECKSUM_MISMATCH,
        phase=PromotionPhase.VERIFICATION,
        message="mismatch",
        retryable=False,
    )
    runtime_fakes.raise_from_bundle = expected
    runtime_fakes.install(monkeypatch)
    _install_failing_implicit_cleanup(monkeypatch, tmp_path)

    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )

    assert raised.value is expected


def test_unexpected_error_is_wrapped(
    monkeypatch, promotion_request, connections, runtime_fakes
):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.raise_from_bundle = RuntimeError("unexpected")
    with pytest.raises(PromotionError) as raised:
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )
    assert raised.value.code is PromotionErrorCode.UNEXPECTED_ERROR
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_logs_never_include_exception_credentials(
    monkeypatch, promotion_request, connections, runtime_fakes, caplog
):
    runtime_fakes.install(monkeypatch)
    runtime_fakes.raise_from_bundle = RuntimeError("client_secret=do-not-log")
    with pytest.raises(PromotionError):
        promote_model_version(
            promotion_request,
            source=connections.source,
            destination=connections.destination,
        )
    assert "do-not-log" not in caplog.text


def test_top_level_package_exports_promotion_api():
    from model_artifact_promoter import (
        MetadataSelection,
        PromotionDisposition,
        PromotionError,
        PromotionErrorCode,
        PromotionPhase,
        PromotionRequest,
        PromotionResult,
        WorkspaceConnection,
        promote_model_version,
    )

    assert MetadataSelection is not None
    assert PromotionDisposition is not None
    assert PromotionError is not None
    assert PromotionErrorCode is not None
    assert PromotionPhase is not None
    assert PromotionRequest is not None
    assert PromotionResult is not None
    assert WorkspaceConnection is not None
    assert callable(promote_model_version)
