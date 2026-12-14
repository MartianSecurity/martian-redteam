"""A reference as an extractor finds it, before it is placed in a file."""

from __future__ import annotations

from dataclasses import dataclass, replace

from martian.scanner.artifacts import PinState, ReferenceKind, ReferenceRole
from martian.scanner.references.specs import PackageSpec, RepositorySpec


@dataclass(frozen=True)
class Found:
    """``start`` and ``end`` are character offsets into the text the extractor was given."""

    kind: ReferenceKind
    role: ReferenceRole
    value: str
    target: str
    via: str
    start: int
    end: int
    ecosystem: str | None = None
    name: str | None = None
    version: str | None = None
    pin: PinState | None = None
    direct: bool = True
    pulled_in_by: tuple[str, ...] = ()
    lockfile_importers: tuple[str, ...] = ()

    def shifted(self, offset: int) -> Found:
        return replace(self, start=self.start + offset, end=self.end + offset)


def package(spec: PackageSpec, role: ReferenceRole, value: str, via: str, start: int, end: int) -> Found:
    return Found(
        ReferenceKind.PACKAGE,
        role,
        value,
        spec.target,
        via,
        start,
        end,
        ecosystem=spec.ecosystem,
        name=spec.name,
        version=spec.version,
        pin=spec.pin,
    )


def repository(spec: RepositorySpec, role: ReferenceRole, value: str, via: str, start: int, end: int) -> Found:
    return Found(
        ReferenceKind.GIT_REPOSITORY,
        role,
        value,
        spec.target,
        via,
        start,
        end,
        ecosystem="github" if spec.host == "github.com" else spec.host,
        name=f"{spec.owner}/{spec.repo}",
        version=spec.ref,
        pin=spec.pin,
    )
