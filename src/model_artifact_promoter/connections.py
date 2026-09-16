from dataclasses import dataclass
from urllib.parse import urlparse

from databricks.sdk import WorkspaceClient
from mlflow.tracking import MlflowClient


def normalize_host(host: str) -> str:
    """Return a canonical HTTP(S) workspace host without a trailing slash."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be non-empty")
    parsed = urlparse(host if "://" in host else f"https://{host}")
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("host must be an HTTP(S) host")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}".rstrip("/")


def _is_public_http_host(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


@dataclass(frozen=True)
class WorkspaceConnection:
    mlflow_client: MlflowClient
    workspace_client: WorkspaceClient
    profile: str | None = None

    @classmethod
    def from_profile(cls, profile: str) -> "WorkspaceConnection":
        if not isinstance(profile, str) or not profile.strip():
            raise ValueError("profile must be non-empty")
        profile = profile.strip()
        return cls(
            mlflow_client=MlflowClient(
                tracking_uri=f"databricks://{profile}",
                registry_uri=f"databricks-uc://{profile}",
            ),
            workspace_client=WorkspaceClient(profile=profile),
            profile=profile,
        )

    @classmethod
    def from_clients(
        cls,
        mlflow_client: MlflowClient,
        workspace_client: WorkspaceClient,
    ) -> "WorkspaceConnection":
        tracking_uri = getattr(mlflow_client, "tracking_uri", None)
        if not isinstance(tracking_uri, str) or not tracking_uri.strip():
            raise ValueError("injected mlflow_client must expose a tracking_uri")

        workspace_host = getattr(getattr(workspace_client, "config", None), "host", None)
        if _is_public_http_host(tracking_uri) and _is_public_http_host(workspace_host):
            if normalize_host(tracking_uri) != normalize_host(workspace_host):
                raise ValueError("injected clients must target the same host")

        return cls(mlflow_client=mlflow_client, workspace_client=workspace_client)
