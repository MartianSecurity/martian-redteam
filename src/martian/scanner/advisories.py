"""An imported advisory database: OSV records read from an export, for vulnerability checks without
asking OSV over the network (MartianSecurity/martian-notes#522).

A site whose scanner worker may not reach the internet downloads OSV's exports elsewhere (one zip per
ecosystem, ``https://osv-vulnerabilities.storage.googleapis.com/<ecosystem>/all.zip``), carries them in
and builds the database once::

    martian-scanner advisory-db build --out advisories.db PyPI-all.zip npm-all.zip

The database is a SQLite file the worker opens read-only (``SCANNER_ADVISORY_DB``) and ``scan`` opens
with ``--advisory-db``. When one is given, the OSV lookups of a scan are answered from it and OSV is
never asked over the network; the receipt of each answer names the database, when it was built and
the SHA-256 of every export it was built from, so a finding says how old the knowledge behind it is.

Only the PyPI and npm records are kept, the ecosystems the scanner checks packages of. A record is
data: it is parsed as JSON and never run. Whether a version is affected follows OSV's rules: the
record's ``versions`` list, then its ``SEMVER`` and ``ECOSYSTEM`` ranges, compared with the ordering of
the ecosystem (semantic versions for npm, PEP 440 for PyPI). A version or a range bound that cannot be
compared makes the answer for that package unknown, never "no advisories".
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from martian.evals._digits import ascii_digits
from martian.scanner.references.specs import NPM, PYPI, pypi_normalise

SCHEMA_VERSION = 1
OSV_ECOSYSTEMS: Mapping[str, str] = {"PyPI": PYPI, "npm": NPM}
"""OSV's ecosystem name to the scanner's."""
MAX_RECORD_BYTES = 4 * 1024 * 1024
"""A record larger than this is not read; it is counted as refused in the build summary."""


class AdvisoryDatabaseError(ValueError):
    """The database cannot be built or opened. The message is safe to print."""


class NotComparable(ValueError):
    """A version, or a bound of a range, that the ecosystem's ordering cannot place."""


# --- version ordering -----------------------------------------------------------------------------

_SEMVER = re.compile(
    r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-((?:[0-9A-Za-z-]+)(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z.-]+)?$"
)
_PEP440 = re.compile(
    r"^\s*v?(?:(?P<epoch>[0-9]+)!)?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_l>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>[0-9]*))?"
    r"(?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]*))?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]*))?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?\s*$",
    re.IGNORECASE,
)
_PRE_ORDER = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}
_LOW = -1
_HIGH = 1 << 62

VersionKey = tuple[Any, ...]


def semver_key(version: str) -> VersionKey:
    """The order of a semantic version (semver.org, section 11): a pre-release sorts before its release."""
    match = _SEMVER.match(version.strip())
    if match is None:
        raise NotComparable(f"{version!r} is not a semantic version")
    major, minor, patch, pre = match.groups()
    if pre is None:
        return (int(major), int(minor), int(patch), 1, ())
    parts = tuple((0, int(part), "") if ascii_digits(part) else (1, 0, part) for part in pre.split("."))
    return (int(major), int(minor), int(patch), 0, parts)


def pep440_key(version: str) -> VersionKey:
    """The order of a PEP 440 version: epoch, release, then dev < pre < release < post."""
    match = _PEP440.match(version)
    if match is None:
        raise NotComparable(f"{version!r} is not a PEP 440 version")
    release = [int(part) for part in match["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    post_n = match["post_n1"] or match["post_n2"]
    has_post = match["post_n1"] is not None or match["post_l"] is not None
    has_dev = match["dev_l"] is not None
    if match["pre_l"] is not None:
        pre: tuple[int, int] = (_PRE_ORDER[match["pre_l"].lower()], int(match["pre_n"] or 0))
    elif has_dev and not has_post:
        pre = (_LOW, 0)
    else:
        pre = (_HIGH, 0)
    post = int(post_n or 0) if has_post else _LOW
    dev = int(match["dev_n"] or 0) if has_dev else _HIGH
    return (int(match["epoch"] or 0), tuple(release), pre, post, dev)


def _key(ecosystem: str, version: str) -> VersionKey:
    return semver_key(version) if ecosystem == NPM else pep440_key(version)


def is_affected(entry: Mapping[str, Any], ecosystem: str, version: str) -> bool:
    """Whether ``version`` is affected by one ``affected`` entry of an OSV record (OSV schema,
    "Evaluation"). Raises :class:`NotComparable` when a range that could include it cannot be compared."""
    listed = entry.get("versions")
    if isinstance(listed, list) and version in {str(item) for item in listed}:
        return True
    ranges = entry.get("ranges")
    if not isinstance(ranges, list):
        return False
    target: VersionKey | None = None
    for item in ranges:
        if not isinstance(item, Mapping) or item.get("type") not in {"SEMVER", "ECOSYSTEM"}:
            continue  # GIT ranges are commits, not versions
        if target is None:
            target = _key(ecosystem, version)
        if _in_range(item.get("events"), ecosystem, target):
            return True
    return False


def _in_range(events: Any, ecosystem: str, target: VersionKey) -> bool:
    if not isinstance(events, list):
        raise NotComparable("a range has no events")
    ordered: list[tuple[VersionKey, int, str]] = []
    for event in events:
        if not isinstance(event, Mapping) or len(event) != 1:
            raise NotComparable("a range event is not one field")
        ((kind, raw),) = event.items()
        if kind == "limit":
            continue
        if kind not in {"introduced", "fixed", "last_affected"}:
            raise NotComparable(f"unknown range event {kind!r}")
        value = str(raw)
        key: VersionKey = (_LOW,) if kind == "introduced" and value == "0" else _key(ecosystem, value)
        # At one version, an introduction comes before a fix, as OSV's evaluation orders them.
        ordered.append((key, 0 if kind == "introduced" else 1, kind))
    ordered.sort(key=lambda item: (item[0], item[1]))
    affected = False
    for key, _order, kind in ordered:
        if kind == "introduced" and (key == (_LOW,) or target >= key):
            affected = True
        elif (
            kind == "fixed"
            and key != (_LOW,)
            and target >= key
            or kind == "last_affected"
            and key != (_LOW,)
            and target > key
        ):
            affected = False
    return affected


# --- building -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildSummary:
    path: str
    built_at: str
    sources: tuple[dict[str, Any], ...]
    advisories: int
    packages: int
    refused: int

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "built_at": self.built_at,
            "sources": list(self.sources),
            "advisories": self.advisories,
            "packages": self.packages,
            "refused": self.refused,
        }


def _records(source: Path) -> Iterator[bytes | None]:
    """Each JSON record in an OSV export zip, or in a folder of record files (symbolic links are not
    followed). ``None`` for a record too large to read."""
    if source.is_symlink():
        raise AdvisoryDatabaseError(f"{source} is a symbolic link")
    if source.is_dir():
        for path in sorted(source.rglob("*.json")):
            if path.is_symlink() or not path.is_file():
                continue
            if any(parent.is_symlink() for parent in path.relative_to(source).parents if parent != Path(".")):
                continue
            yield path.read_bytes() if path.stat().st_size <= MAX_RECORD_BYTES else None
        return
    if not zipfile.is_zipfile(source):
        raise AdvisoryDatabaseError(f"{source} is neither an OSV export zip nor a folder of records")
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.endswith(".json"):
                continue
            if info.file_size > MAX_RECORD_BYTES:
                yield None
                continue
            with archive.open(info) as member:
                data = member.read(MAX_RECORD_BYTES + 1)
            yield data if len(data) <= MAX_RECORD_BYTES else None


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    if path.is_dir():
        for item in sorted(path.rglob("*.json")):
            if item.is_file() and not item.is_symlink():
                hasher.update(item.relative_to(path).as_posix().encode("utf-8") + b"\0")
                hasher.update(item.read_bytes())
        return hasher.hexdigest()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _packages(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    affected = record.get("affected")
    for entry in affected if isinstance(affected, list) else []:
        package = entry.get("package") if isinstance(entry, Mapping) else None
        if not isinstance(package, Mapping):
            continue
        ecosystem = OSV_ECOSYSTEMS.get(str(package.get("ecosystem", "")))
        name = str(package.get("name", "")).strip()
        if ecosystem is None or not name:
            continue
        found.add((ecosystem, normalised(ecosystem, name)))
    return found


def normalised(ecosystem: str, name: str) -> str:
    return pypi_normalise(name) if ecosystem == PYPI else name.lower()


def build(sources: Sequence[Path], out: Path, *, now: datetime | None = None) -> BuildSummary:
    """Build the database at ``out`` (which must not exist) from OSV exports. Written to a temporary file
    beside it and moved into place when complete, so a failed build leaves nothing behind."""
    if not sources:
        raise AdvisoryDatabaseError("name at least one OSV export zip or folder")
    if out.exists() or out.is_symlink():
        raise AdvisoryDatabaseError(f"{out} exists; the database is built into a new file")
    built_at = (now or datetime.now(UTC)).replace(microsecond=0).isoformat()
    partial = out.with_name(out.name + ".partial")
    partial.unlink(missing_ok=True)
    described: list[dict[str, Any]] = []
    advisories = refused = 0
    packages: set[tuple[str, str]] = set()
    connection = sqlite3.connect(partial)
    try:
        connection.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE advisories (id TEXT PRIMARY KEY, modified TEXT, record TEXT NOT NULL);
            CREATE TABLE affected (ecosystem TEXT NOT NULL, name TEXT NOT NULL, advisory_id TEXT NOT NULL,
                                   PRIMARY KEY (ecosystem, name, advisory_id));
            """
        )
        for source in sources:
            if not source.exists():
                raise AdvisoryDatabaseError(f"{source} does not exist")
            count = 0
            for data in _records(source):
                if data is None:
                    refused += 1
                    continue
                try:
                    record = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    refused += 1
                    continue
                if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
                    refused += 1
                    continue
                names = _packages(record)
                if not names:
                    continue
                modified = str(record.get("modified", ""))
                current = connection.execute("SELECT modified FROM advisories WHERE id = ?", (record["id"],)).fetchone()
                if current is not None and str(current[0]) >= modified:
                    continue
                connection.execute(
                    "INSERT OR REPLACE INTO advisories (id, modified, record) VALUES (?, ?, ?)",
                    (record["id"], modified, json.dumps(record, sort_keys=True)),
                )
                connection.execute("DELETE FROM affected WHERE advisory_id = ?", (record["id"],))
                connection.executemany(
                    "INSERT OR IGNORE INTO affected (ecosystem, name, advisory_id) VALUES (?, ?, ?)",
                    [(ecosystem, name, record["id"]) for ecosystem, name in sorted(names)],
                )
                packages |= names
                count += 1
            described.append({"name": source.name, "sha256": _sha256(source), "records": count})
        advisories = int(connection.execute("SELECT count(*) FROM advisories").fetchone()[0])
        meta = {
            "schema": str(SCHEMA_VERSION),
            "built_at": built_at,
            "sources": json.dumps(described, sort_keys=True),
        }
        connection.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", sorted(meta.items()))
        connection.commit()
    except BaseException:
        connection.close()
        partial.unlink(missing_ok=True)
        raise
    connection.close()
    partial.rename(out)
    return BuildSummary(str(out), built_at, tuple(described), advisories, len(packages), refused)


# --- reading --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lookup:
    """The database's answer for one package version: the advisory ids that affect it, or why it has none."""

    ids: tuple[str, ...] = ()
    not_comparable: str | None = None
    """Set when an advisory listed for the package has a range this version cannot be compared with."""


class AdvisoryDatabase:
    """A built database, opened read-only."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise AdvisoryDatabaseError(f"the advisory database {path} is not a file")
        try:
            self._connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            meta = dict(self._connection.execute("SELECT key, value FROM meta").fetchall())
        except sqlite3.Error as error:
            raise AdvisoryDatabaseError(f"{path} is not an advisory database: {error}") from None
        if meta.get("schema") != str(SCHEMA_VERSION):
            raise AdvisoryDatabaseError(
                f"{path} has schema {meta.get('schema')!r}; this scanner reads {SCHEMA_VERSION}"
            )
        self.path = path
        self.built_at = str(meta.get("built_at", ""))
        try:
            self.sources: tuple[dict[str, Any], ...] = tuple(json.loads(str(meta.get("sources", "[]"))))
        except ValueError:
            raise AdvisoryDatabaseError(f"{path} has an unreadable source list") from None

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> AdvisoryDatabase:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def describe(self) -> str:
        """How a receipt names this database: the file, when it was built and each export's digest."""
        exports = ", ".join(f"{item.get('name')} sha256:{str(item.get('sha256', ''))[:12]}" for item in self.sources)
        return f"the imported advisory database {self.path.name}, built {self.built_at} from {exports}"

    def record(self, advisory_id: str) -> dict[str, Any] | None:
        row = self._connection.execute("SELECT record FROM advisories WHERE id = ?", (advisory_id,)).fetchone()
        if row is None:
            return None
        data = json.loads(str(row[0]))
        return data if isinstance(data, dict) else None

    def lookup(self, ecosystem: str, name: str, version: str) -> Lookup:
        """The advisories that affect ``version`` of the package."""
        wanted = next((osv for osv, ours in OSV_ECOSYSTEMS.items() if ours == ecosystem), None)
        rows = self._connection.execute(
            "SELECT advisory_id FROM affected WHERE ecosystem = ? AND name = ? ORDER BY advisory_id",
            (ecosystem, normalised(ecosystem, name)),
        ).fetchall()
        hits: list[str] = []
        for (advisory_id,) in rows:
            record = self.record(str(advisory_id)) or {}
            entries = record.get("affected")
            for entry in entries if isinstance(entries, list) else []:
                package = entry.get("package") if isinstance(entry, Mapping) else None
                if not isinstance(package, Mapping) or package.get("ecosystem") != wanted:
                    continue
                if normalised(ecosystem, str(package.get("name", ""))) != normalised(ecosystem, name):
                    continue
                try:
                    if is_affected(entry, ecosystem, version):
                        hits.append(str(advisory_id))
                        break
                except NotComparable as error:
                    return Lookup(not_comparable=f"{advisory_id}: {error}")
        return Lookup(ids=tuple(hits))
