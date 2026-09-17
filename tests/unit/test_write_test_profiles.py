import configparser
import stat
import sys

import pytest

from tests.integration import write_test_profiles


@pytest.mark.parametrize(
    ("auth", "variables", "expected"),
    [
        (
            "token",
            {
                "MAP_SOURCE_HOST": " https://source.example ",
                "MAP_SOURCE_TOKEN": "source-token",
                "MAP_DESTINATION_HOST": "https://destination.example",
                "MAP_DESTINATION_TOKEN": "destination-token",
            },
            {
                "source-test": {
                    "host": "https://source.example",
                    "token": "source-token",
                },
                "destination-test": {
                    "host": "https://destination.example",
                    "token": "destination-token",
                },
            },
        ),
        (
            "oauth-m2m",
            {
                "MAP_SOURCE_HOST": "https://source.example",
                "MAP_SOURCE_CLIENT_ID": "source-client",
                "MAP_SOURCE_CLIENT_SECRET": "source-secret",
                "MAP_DESTINATION_HOST": "https://destination.example",
                "MAP_DESTINATION_CLIENT_ID": "destination-client",
                "MAP_DESTINATION_CLIENT_SECRET": "destination-secret",
            },
            {
                "source-test": {
                    "host": "https://source.example",
                    "auth_type": "oauth-m2m",
                    "client_id": "source-client",
                    "client_secret": "source-secret",
                },
                "destination-test": {
                    "host": "https://destination.example",
                    "auth_type": "oauth-m2m",
                    "client_id": "destination-client",
                    "client_secret": "destination-secret",
                },
            },
        ),
    ],
)
def test_main_writes_private_profiles(
    tmp_path, monkeypatch, auth, variables, expected
):
    for name in tuple(variables):
        monkeypatch.setenv(name, variables[name])
    output = tmp_path / "nested" / "databrickscfg"
    monkeypatch.setattr(
        sys,
        "argv",
        ["write_test_profiles.py", "--auth", auth, "--output", str(output)],
    )

    write_test_profiles.main()

    config = configparser.RawConfigParser()
    config.read(output, encoding="utf-8")
    assert {section: dict(config[section]) for section in config.sections()} == expected
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_profile_values_reports_only_missing_key(monkeypatch):
    monkeypatch.setenv("MAP_SOURCE_HOST", "https://source.example")
    monkeypatch.delenv("MAP_SOURCE_TOKEN", raising=False)

    with pytest.raises(SystemExit) as raised:
        write_test_profiles.profile_values("source", "token")

    assert str(raised.value) == "missing: MAP_SOURCE_TOKEN"
    assert "source.example" not in str(raised.value)
