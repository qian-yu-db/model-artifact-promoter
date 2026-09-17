"""Safe literals for public MLflow search-filter APIs."""


def mlflow_filter_literal(value: str) -> str:
    """Return a quoted MLflow filter literal without changing its value."""
    if not isinstance(value, str):
        raise ValueError("MLflow filter values must be strings")
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value:
        return f'"{value}"'
    raise ValueError(
        "MLflow filter values containing both single and double quotes are unsupported"
    )
