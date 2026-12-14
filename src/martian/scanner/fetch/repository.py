"""Fetch a repository without cloning it (MartianSecurity/martian-notes#445).

Cloning is itself an attack surface: a repository's configuration can name submodules on any
transport (``ext::`` runs a command), and a clone runs hooks and filters. So the Scanner does not run
Git at all. For a GitHub repository it downloads the host's archive of the named ref (or ``HEAD``)
through the safe fetcher, so the address check, the redirect checks and the size and time caps
apply, and unpacks it with the bundle unpacker (``martian.scanner.bundle``), which refuses links,
devices, path escapes and oversized members and writes nothing executable.

What this gives up, on purpose:

- **No submodules.** An archive does not contain them. Each one ``.gitmodules`` names is listed as
  not fetched, so the result says what it did not read.
- **No hooks, filters or Git configuration.** Nothing in the archive is run; a ``.git`` folder in a
  crafted archive is unpacked as plain files and read as data.
- **GitHub only.** Another host's repository is not fetched and is reported as not fetched.
"""

from __future__ import annotations

import configparser
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from martian.scanner.artifacts import Reference, ReferenceKind
from martian.scanner.bundle import BundleError, Limits, unpack, with_unpack_report
from martian.scanner.fetch.http import Fetched, Fetcher, FetchState, Identity
from martian.scanner.model import ScanResult, SkippedFile

ARCHIVE_LIMITS = Limits(max_members=5_000, max_total_bytes=64 * 1024 * 1024, max_stream_bytes=128 * 1024 * 1024)


@dataclass(frozen=True)
class FetchedRepository:
    """A repository as its archive gave it: the files read, what was refused, and the submodules not fetched."""

    fetched: Fetched
    """The archive download, with its hops and the archive's hash."""
    result: ScanResult | None = None
    """The inventory of the unpacked files: their digest, every file read and every member refused."""
    files: Mapping[str, bytes] = field(default_factory=dict, repr=False)
    """The bytes of every file read, by path inside the archive."""
    submodules: tuple[str, ...] = ()
    """Submodule paths ``.gitmodules`` names. None of them is fetched."""
    detail: str | None = None
    """Why the archive could not be unpacked, when it could not."""
    others: tuple[Fetched, ...] = ()
    """For a plugin or marketplace read file by file: the fetches after the first."""
    absent: tuple[str, ...] = ()
    """Files a plugin or marketplace may hold that the host answered 404 for."""
    manifests_only: bool = False
    """Read file by file, the known manifest files only (:func:`fetch_manifests`)."""

    @property
    def fetches(self) -> tuple[Fetched, ...]:
        return (self.fetched, *self.others)

    @property
    def complete(self) -> bool:
        """The whole archive was read and unpacked with nothing refused."""
        if self.manifests_only:
            return (
                self.result is not None
                and all(item.state is FetchState.COMPLETE or item.status == 404 for item in self.fetches)
                and any(item.state is FetchState.COMPLETE for item in self.fetches)
            )
        return (
            self.fetched.state is FetchState.COMPLETE
            and self.result is not None
            and self.result.coverage.complete
            and not self.result.coverage.skipped
            and not self.submodules
        )


def archive_url(reference: Reference) -> str | None:
    """The archive address of a GitHub repository reference at its ref, or ``None`` for another host."""
    if reference.kind is not ReferenceKind.GIT_REPOSITORY or not reference.target.startswith("github.com/"):
        return None
    _, owner, repo = reference.target.split("/", 2)
    ref = reference.version or "HEAD"
    return f"https://github.com/{quote(owner)}/{quote(repo)}/archive/{quote(ref, safe='')}.tar.gz"


def fetch_repository(
    fetcher: Fetcher, url: str, scratch: Path, identity: Identity = Identity.SCANNER
) -> FetchedRepository:
    """Download a repository archive from ``url`` and unpack it in a fresh folder under ``scratch``."""
    from martian.scanner.pipeline import read_inventory

    fetched = fetcher.fetch(url, identity, max_bytes=fetcher.settings.repository_max_bytes, binary=True)
    if fetched.state is not FetchState.COMPLETE:
        return FetchedRepository(fetched)
    work = Path(tempfile.mkdtemp(prefix="repo-", dir=scratch))
    try:
        archive = work / "archive"
        archive.write_bytes(fetched.body)
        target = work / "files"
        target.mkdir(mode=0o700)
        try:
            report = unpack(archive, target, limits=ARCHIVE_LIMITS)
        except BundleError as error:
            return FetchedRepository(fetched, detail=f"the archive could not be unpacked: {error}")
        result, files = read_inventory(target)
        result = with_unpack_report(result, report)
        return FetchedRepository(fetched, result, files, submodules(files))
    finally:
        shutil.rmtree(work, ignore_errors=True)


MARKETPLACE_FILES: tuple[str, ...] = (".claude-plugin/marketplace.json",)
PLUGIN_FILES: tuple[str, ...] = (".claude-plugin/plugin.json", ".mcp.json", "hooks/hooks.json")
"""What a Claude Code plugin loads that can run code or start servers: its manifest, its MCP servers and
its hooks. A plugin's skills, commands and agents are not read this way."""


def raw_base(reference: Reference) -> str | None:
    """The raw file address prefix of a GitHub repository reference at its ref (``HEAD`` when it names none)."""
    if reference.kind is not ReferenceKind.GIT_REPOSITORY or not reference.target.startswith("github.com/"):
        return None
    _, owner, repo = reference.target.split("/", 2)
    ref = reference.version or "HEAD"
    return f"https://raw.githubusercontent.com/{quote(owner)}/{quote(repo)}/{quote(ref, safe='')}/"


def fetch_manifests(
    fetcher: Fetcher, base: str, paths: tuple[str, ...], scratch: Path, identity: Identity = Identity.SCANNER
) -> FetchedRepository:
    """Fetch the known files of a plugin or marketplace one by one from ``base`` and read them as a folder,
    so the parsers and the references stage read them as they read an add-on. A 404 is an absent file."""
    from martian.scanner.pipeline import read_inventory

    fetched = [fetcher.fetch(base + path, identity) for path in paths]
    absent = tuple(path for path, item in zip(paths, fetched, strict=True) if item.status == 404)
    work = Path(tempfile.mkdtemp(prefix="manifests-", dir=scratch))
    try:
        target = work / "files"
        target.mkdir(mode=0o700)
        for path, item in zip(paths, fetched, strict=True):
            if item.state is FetchState.COMPLETE:
                destination = target / path
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                destination.write_bytes(item.body)
                destination.chmod(0o600)
        result, files = read_inventory(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return FetchedRepository(fetched[0], result, files, others=tuple(fetched[1:]), absent=absent, manifests_only=True)


def submodules(files: Mapping[str, bytes]) -> tuple[str, ...]:
    """The submodule paths every ``.gitmodules`` in the archive names, read as data."""
    found: list[str] = []
    for path, data in sorted(files.items()):
        if path.rsplit("/", 1)[-1] != ".gitmodules":
            continue
        folder = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            parser.read_string(data.decode("utf-8", errors="replace"))
        except configparser.Error:
            found.append(f"{path} (could not be read)")
            continue
        for section in parser.sections():
            found.append(folder + parser.get(section, "path", fallback=section))
    return tuple(found)


def not_fetched_members(repository: FetchedRepository) -> tuple[SkippedFile, ...]:
    """Every member the archive's unpack or inventory did not read."""
    if repository.result is None:
        return ()
    return repository.result.coverage.skipped
