"""Write explicit, short-lived Databricks profiles for integration CI."""

import argparse
import configparser
import os
from pathlib import Path


def profile_values(side, auth):
    prefix = f"MAP_{side.upper()}_"
    names = [prefix + "HOST"]
    names += (
        [prefix + "TOKEN"]
        if auth == "token"
        else [prefix + "CLIENT_ID", prefix + "CLIENT_SECRET"]
    )
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    values = {"host": os.environ[prefix + "HOST"].strip()}
    if auth == "token":
        values["token"] = os.environ[prefix + "TOKEN"].strip()
    else:
        values.update(
            auth_type="oauth-m2m",
            client_id=os.environ[prefix + "CLIENT_ID"].strip(),
            client_secret=os.environ[prefix + "CLIENT_SECRET"].strip(),
        )
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth", choices=("token", "oauth-m2m"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = configparser.RawConfigParser()
    config["source-test"] = profile_values("source", args.auth)
    config["destination-test"] = profile_values("destination", args.auth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        config.write(handle)
    args.output.chmod(0o600)


if __name__ == "__main__":
    main()
