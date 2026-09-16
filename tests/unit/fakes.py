class FakeRemoteError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code

    def get_http_status_code(self) -> int:
        return self.status_code


def mlflow_not_found_error() -> FakeRemoteError:
    return FakeRemoteError(404, "resource does not exist")


def mlflow_http_error(status_code: int) -> FakeRemoteError:
    return FakeRemoteError(status_code, f"remote status {status_code}")


def resource_already_exists_error() -> FakeRemoteError:
    return FakeRemoteError(409, "resource already exists")


def raise_or_return(value):
    if isinstance(value, Exception):
        raise value
    return value
