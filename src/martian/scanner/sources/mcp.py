"""An entry of the official MCP Registry.

``GET registry.modelcontextprotocol.io/v0/servers/{name}/versions/{version}`` (``latest`` without a version)
answers ``{"server": {...}, "_meta": {...}}``. The server object is written as ``server.json``, as
published. The first npm or PyPI package it names is fetched at its version into ``package/``
(:mod:`.packages`), since that is what a client installs; other packages and a remote server's URL are
recorded in ``resolved`` and not fetched.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from martian.scanner.resolvers.session import Session
from martian.scanner.sources import Fetched, SourceError, answer_of, write_file
from martian.scanner.sources.packages import fetch_package

REGISTRY = "https://registry.modelcontextprotocol.io"


def fetch_entry(spec: Mapping[str, Any], session: Session, root: Path) -> Fetched:
    name = str(spec["name"])
    version = spec.get("version") or "latest"
    exchange = session.ask(
        "mcp-registry", f"{REGISTRY}/v0/servers/{quote(name, safe='')}/versions/{quote(str(version))}"
    )
    data = answer_of(exchange, f"The MCP Registry entry {name} {version}")
    server = data.get("server") if isinstance(data, dict) and isinstance(data.get("server"), dict) else data
    if not isinstance(server, dict) or server.get("name") != name or not isinstance(server.get("version"), str):
        raise SourceError(
            "source_unexpected", f"The MCP Registry answered for {name} in an unexpected shape", retryable=False
        )
    receipts = [
        session.receipt(exchange, f"MCP Registry {name}: version {server['version']}", session.settings.recheck.mutable)
    ]
    write_file(root, "server.json", (json.dumps(server, indent=2, sort_keys=True) + "\n").encode())
    packages = [item for item in server.get("packages") or [] if isinstance(item, dict)]
    remotes = [
        str(item.get("url")) for item in server.get("remotes") or [] if isinstance(item, dict) and item.get("url")
    ]
    named = [
        f"{item.get('registryType')}:{item.get('identifier')}@{item.get('version') or 'latest'}" for item in packages
    ]
    resolved: dict[str, Any] = {
        "name": name,
        "version": server["version"],
        "packages": ",".join(named)[:1000],
        "remotes": ",".join(remotes)[:1000],
    }
    fetchable = next(
        (
            item
            for item in packages
            if item.get("registryType") in ("npm", "pypi") and isinstance(item.get("identifier"), str)
        ),
        None,
    )
    if fetchable is not None:
        folder = root / "package"
        folder.mkdir(mode=0o700)
        package = fetch_package(
            str(fetchable["registryType"]),
            str(fetchable["identifier"]),
            fetchable.get("version") if isinstance(fetchable.get("version"), str) else None,
            session,
            folder,
        )
        receipts += package.receipts
        resolved |= {
            "package_fetched": f"{fetchable['registryType']}:{fetchable['identifier']}@"
            f"{package.resolved.get('version')}",
            "package_files": package.resolved.get("files"),
        }
        if package.resolved.get("not_unpacked"):
            resolved["not_unpacked"] = package.resolved["not_unpacked"]
    return Fetched(root, "mcp_registry", resolved, tuple(receipts))
