"""Open archives found inside a scan, in memory, so their members are scanned too (MartianSecurity/martian-notes#424).

A skill can carry its payload in a zip, a jar, an Office document (a zip) or a tar file, where a
scanner that reads only loose files does not look. The pipeline opens each such archive one level
deep, with the same member checks the bundle unpacker applies, and hands its members to the rules
as files named ``<archive path>!/<member path>``.

Nothing is written to disk. Every member is read through a byte counter. Names that escape, links,
devices, encrypted or unsupported members, and members over the size or ratio caps are refused and
listed in the coverage. A member count, a byte total across the scan and, for tar, a stream
position and ratio cap stop the opening; the archive then stays in ``not_inspected`` and the member
it stopped at is listed. An archive inside an archive is not opened: it is listed as not inspected.
Formats other than zip and tar (7-Zip, RAR, zstandard, a lone gzip stream) are not opened.
"""

from __future__ import annotations

import io
import stat
import tarfile
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import IO

from martian.scanner.bundle import (
    HeaderRefused,
    Limits,
    link_escapes,
    member_parts,
    open_tar,
    shown_name,
    zip_link_reason,
)
from martian.scanner.model import SkippedFile, SkipReason
from martian.scanner.pipeline import MAX_FILE_BYTES

_CHUNK = 64 * 1024
SEPARATOR = "!/"
"""Joins an archive's path and a member's path: ``assets/report.docx!/word/document.xml``."""


@dataclass(frozen=True)
class NestedLimits:
    max_members: int = 1_000
    """Members per archive."""
    max_member_bytes: int = MAX_FILE_BYTES
    max_total_bytes: int = 64 * 1024 * 1024
    """Bytes read from members of every archive in one scan."""
    max_ratio: int = 100
    ratio_floor_bytes: int = 1024 * 1024
    max_stream_bytes: int = 256 * 1024 * 1024
    names: Limits = field(default_factory=Limits)
    """The name checks (depth, component length) shared with the bundle unpacker."""


DEFAULT_NESTED_LIMITS = NestedLimits()


@dataclass(frozen=True)
class NestedMember:
    path: str
    """``<archive path>!/<member path>``."""
    data: bytes = field(repr=False)
    container: str


@dataclass(frozen=True)
class NestedOutcome:
    members: tuple[NestedMember, ...]
    skipped: tuple[SkippedFile, ...]
    """Members refused, and the member an incomplete opening stopped at."""
    opened: tuple[str, ...]
    """Archives opened completely: every member was read or is listed in ``skipped``."""


class _Stop(Exception):
    def __init__(self, reason: SkipReason) -> None:
        super().__init__(reason)
        self.reason = reason


class _Refuse(Exception):
    def __init__(self, reason: SkipReason) -> None:
        super().__init__(reason)
        self.reason = reason


def open_archives(archives: Sequence[tuple[str, bytes]], limits: NestedLimits = DEFAULT_NESTED_LIMITS) -> NestedOutcome:
    """Open each ``(path, bytes)`` archive one level deep, within one shared byte budget."""
    budget = [limits.max_total_bytes]
    members: list[NestedMember] = []
    skipped: list[SkippedFile] = []
    opened: list[str] = []
    for path, data in sorted(archives):
        if budget[0] <= 0:
            break
        opener = _Opener(path, limits, budget)
        try:
            complete = opener.open(data)
        except _NotAnArchive:
            continue
        members.extend(opener.members.values())
        skipped.extend(opener.skipped)
        if complete:
            opened.append(path)
    return NestedOutcome(
        tuple(sorted(members, key=lambda item: item.path)),
        tuple(sorted(skipped, key=lambda item: item.path)),
        tuple(opened),
    )


class _NotAnArchive(Exception):
    """A format this module does not open, or an archive too damaged to list."""


class _Opener:
    def __init__(self, path: str, limits: NestedLimits, budget: list[int]) -> None:
        self.path = path
        self.limits = limits
        self.budget = budget
        self.members: dict[str, NestedMember] = {}
        self.duplicates: set[str] = set()
        self.skipped: list[SkippedFile] = []
        self.count = 0

    def open(self, data: bytes) -> bool:
        """Read the members; whether every member was read or refused."""
        if data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            try:
                archive = zipfile.ZipFile(io.BytesIO(data))
            except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError) as error:
                raise _NotAnArchive from error
            with archive:
                return self._zip(archive)
        try:
            tar = open_tar(io.BytesIO(data), self.limits.names)
        except (tarfile.TarError, EOFError, OSError, zlib.error, ValueError) as error:
            raise _NotAnArchive from error
        with tar:
            return self._tar(tar, len(data))

    def _zip(self, archive: zipfile.ZipFile) -> bool:
        for info in archive.infolist():
            try:
                self._count()
                if info.is_dir():
                    continue
                self._zip_member(archive, info)
            except _Refuse as refusal:
                self._refuse(info.filename, refusal.reason)
            except _Stop as stop:
                self._skip(info.filename, stop.reason)
                return False
        return True

    def _zip_member(self, archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
        parts = self._parts(info.filename)
        mode = info.external_attr >> 16 if info.create_system == 3 else 0
        if stat.S_ISLNK(mode):
            raise _Refuse(zip_link_reason(archive, info))
        if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
            raise _Refuse(SkipReason.DEVICE)
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise _Refuse(SkipReason.NOT_REGULAR)
        if info.flag_bits & 0x1:
            raise _Refuse(SkipReason.ENCRYPTED)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            raise _Refuse(SkipReason.UNSUPPORTED)
        self._check_size(info.file_size)
        if info.file_size > self.limits.ratio_floor_bytes and (
            info.compress_size == 0 or info.file_size / info.compress_size > self.limits.max_ratio
        ):
            raise _Refuse(SkipReason.RATIO_EXCEEDED)
        try:
            with archive.open(info) as reader:
                data = self._read(reader)
        except (zipfile.BadZipFile, EOFError, zlib.error, OSError, RuntimeError, ValueError) as error:
            # ValueError: a local header offset that points before the archive ("negative seek value").
            raise _Refuse(SkipReason.CORRUPT) from error
        except NotImplementedError as error:
            raise _Refuse(SkipReason.UNSUPPORTED) from error
        self._keep(parts, data)

    def _tar(self, tar: tarfile.TarFile, compressed: int) -> bool:
        while True:
            try:
                member = tar.next()
            except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
                reason = error.reason if isinstance(error, HeaderRefused) else SkipReason.CORRUPT
                self._skip(f"(after member {self.count})", reason)
                return False
            if member is None:
                return True
            try:
                self._count()
                self._tar_member(tar, member)
            except _Refuse as refusal:
                self._refuse(member.name, refusal.reason)
            except _Stop as stop:
                self._skip(member.name, stop.reason)
                return False
            following = member.offset_data + -(-member.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
            if following > self.limits.max_stream_bytes:
                self._skip(member.name, SkipReason.LIMIT_REACHED)
                return False
            if following > self.limits.ratio_floor_bytes and following > compressed * self.limits.max_ratio:
                self._skip(member.name, SkipReason.RATIO_EXCEEDED)
                return False

    def _tar_member(self, tar: tarfile.TarFile, member: tarfile.TarInfo) -> None:
        parts = self._parts(member.name)
        if member.isdir():
            return
        if member.issym():
            # A link whose target leaves the archive is an escape, not only a link (MartianSecurity/martian-notes#515).
            raise _Refuse(SkipReason.PATH_ESCAPE if link_escapes(member.name, member.linkname) else SkipReason.SYMLINK)
        if member.islnk():
            raise _Refuse(SkipReason.HARDLINK)
        if member.ischr() or member.isblk():
            raise _Refuse(SkipReason.DEVICE)
        if not member.isreg():
            raise _Refuse(SkipReason.NOT_REGULAR)
        self._check_size(member.size)
        try:
            reader = tar.extractfile(member)
            if reader is None:
                raise _Refuse(SkipReason.NOT_REGULAR)
            with reader:
                data = self._read(reader)
        except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
            raise _Stop(SkipReason.CORRUPT) from error
        self._keep(parts, data)

    # shared

    def _count(self) -> None:
        if self.count >= self.limits.max_members:
            raise _Stop(SkipReason.LIMIT_REACHED)
        self.count += 1

    def _parts(self, name: str) -> list[str]:
        reason, parts = member_parts(name, self.limits.names)
        if reason is not None:
            raise _Refuse(reason)
        return parts

    def _check_size(self, size: int) -> None:
        if size > self.limits.max_member_bytes:
            raise _Refuse(SkipReason.TOO_LARGE)
        if size > self.budget[0]:
            raise _Stop(SkipReason.LIMIT_REACHED)

    def _read(self, reader: IO[bytes]) -> bytes:
        """Read a member through a counter: a member that inflates past what it declared is cut off."""
        chunks: list[bytes] = []
        total = 0
        while chunk := reader.read(_CHUNK):
            total += len(chunk)
            if total > self.limits.max_member_bytes:
                raise _Refuse(SkipReason.TOO_LARGE)
            if total > self.budget[0]:
                raise _Stop(SkipReason.LIMIT_REACHED)
            chunks.append(chunk)
        self.budget[0] -= total
        return b"".join(chunks)

    def _keep(self, parts: list[str], data: bytes) -> None:
        relative = "/".join(parts)
        if relative in self.duplicates:
            raise _Refuse(SkipReason.DUPLICATE_NAME)
        if relative in self.members:
            # Two members claim one path. Keep neither: extractors disagree on which one wins.
            del self.members[relative]
            self.duplicates.add(relative)
            raise _Refuse(SkipReason.DUPLICATE_NAME)
        self.members[relative] = NestedMember(f"{self.path}{SEPARATOR}{relative}", data, self.path)

    def _refuse(self, name: str, reason: SkipReason) -> None:
        if reason is SkipReason.DUPLICATE_NAME:
            name = "/".join(part for part in name.split("/") if part not in ("", "."))
            if any(item.path == self._name(name) and item.reason is reason for item in self.skipped):
                return
        self._skip(name, reason)

    def _skip(self, name: str, reason: SkipReason) -> None:
        self.skipped.append(SkippedFile(self._name(name), reason))

    def _name(self, name: str) -> str:
        """A member name as listed in the coverage: inside its archive, never empty."""
        return f"{self.path}{SEPARATOR}{shown_name(name, self.limits.names)}"
