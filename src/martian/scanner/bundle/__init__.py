"""Unpack a scan bundle (zip or tar) safely, and report every member that was not unpacked.

Unpacking is an attack surface, so each member is checked before anything is written, and the
standard library's ``extractall`` is never used:

- A name that is absolute, climbs out with ``..``, holds a backslash or NUL, or is too deep or
  too long is refused.
- Symbolic links, hard links, devices, FIFOs and unknown member types are refused, never created.
- Encrypted members and unsupported compression are refused.
- A member larger than the file cap, or whose declared size is more than the ratio cap times its
  compressed size, is refused. Bytes are counted while they are written, so a member that
  decompresses to more than it declared is cut off, removed and refused.
- When two members claim the same path, neither is kept, because tools disagree on which wins.
- The member count, the total bytes written and, for tar, the decompressed stream position and its
  compression ratio are capped. Reaching a cap, or finding the archive corrupt part way, stops the
  unpack: the member it stopped at is reported and the result is marked incomplete.
- Tar headers are read by :class:`SafeTarInfo`: an extended header (a GNU long name or link, a pax
  header) larger than ``max_header_bytes`` is refused before it is read into memory, sparse members are
  not read, and an archive that goes on past a header the standard library would treat as its end
  (an invalid or cut header, or a lone zero block before more members, which GNU tar reads past) is
  incomplete, never complete.

Files are written with mode 0600 and folders with 0700, so nothing unpacked is executable. The
scratch folder should also be mounted ``noexec`` (the chart, MartianSecurity/martian-notes#396).
Every refusal is a :class:`SkippedFile` that :func:`scan_bundle` puts in the scan's coverage.
"""

from __future__ import annotations

import os
import re
import stat
import tarfile
import tarfile as _tar
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, BinaryIO

from martian.scanner.model import ScanResult, SkippedFile, SkipReason
from martian.scanner.pipeline import MAX_FILE_BYTES, run_inventory

_CHUNK = 64 * 1024
_DRIVE = re.compile(r"^[A-Za-z]:")


class BundleError(Exception):
    """The bundle cannot be unpacked at all: not a zip or tar archive, or the target is unusable."""


@dataclass(frozen=True)
class Limits:
    """The caps an unpack enforces."""

    max_members: int = 10_000
    max_file_bytes: int = MAX_FILE_BYTES
    max_total_bytes: int = 512 * 1024 * 1024
    max_ratio: int = 100
    """Largest decompressed-to-compressed ratio, checked once a member or tar stream passes ``ratio_floor_bytes``."""
    ratio_floor_bytes: int = 1024 * 1024
    max_stream_bytes: int = 1024 * 1024 * 1024
    """How far into a decompressed tar stream the unpacker reads, headers and skipped members included."""
    max_depth: int = 32
    max_component_bytes: int = 255
    max_header_bytes: int = 64 * 1024
    """Largest tar extended header (GNU long name or link, pax header). The standard library reads one whole
    into memory before anything else sees it."""
    max_shown_name: int = 1024
    """A refused member's name is cut to this many characters in the coverage."""


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class UnpackReport:
    """What an unpack wrote and what it refused."""

    format: str
    members_seen: int
    files_written: int
    bytes_written: int
    skipped: tuple[SkippedFile, ...] = field(default_factory=tuple)
    complete: bool = True


class HeaderRefused(tarfile.ReadError):
    """A tar header the unpacker does not read: the archive stops here, with ``reason`` in the coverage."""

    def __init__(self, reason: SkipReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


# The standard library's header errors, which typeshed does not list.
_BAD_HEADER: tuple[type[Exception], ...] = (_tar.InvalidHeaderError, _tar.TruncatedHeaderError)  # type: ignore[attr-defined]
_END_HEADER: type[Exception] = _tar.EOFHeaderError  # type: ignore[attr-defined]


class SafeTarInfo(tarfile.TarInfo):
    """A tar header reader with the caps the standard library lacks (MartianSecurity/martian-notes#518)."""

    max_header_bytes = DEFAULT_LIMITS.max_header_bytes

    @classmethod
    def fromtarfile(cls, tarfile: _tar.TarFile) -> SafeTarInfo:
        try:
            info = super().fromtarfile(tarfile)
        except _BAD_HEADER as error:
            # The standard library ends the archive quietly at a bad header past the first; GNU tar skips to
            # the next header and reads on. What follows was not read, so the archive is not complete.
            raise HeaderRefused(SkipReason.CORRUPT, f"an unreadable header: {error}") from None
        except _END_HEADER:
            # One zero block is the end for the standard library; GNU tar warns of a lone zero block and reads
            # the members after it. Only two zero blocks, or the end of the data, end the archive here.
            assert tarfile.fileobj is not None
            if tarfile.fileobj.read(_tar.BLOCKSIZE).strip(b"\0"):
                raise HeaderRefused(SkipReason.CORRUPT, "members follow a lone zero block") from None
            raise
        except ValueError as error:
            # A number in a pax or sparse header that is not a number.
            raise HeaderRefused(SkipReason.CORRUPT, f"an unreadable header: {error}") from None
        assert isinstance(info, SafeTarInfo)
        return info

    def _proc_member(self, tarfile: _tar.TarFile) -> _tar.TarInfo:
        if self.type in _EXTENDED and self.size > self.max_header_bytes:
            # Refused before the standard library reads it whole into memory.
            raise HeaderRefused(SkipReason.LIMIT_REACHED, f"an extended header of {self.size} bytes")
        if self.type == _tar.GNUTYPE_SPARSE:
            raise HeaderRefused(SkipReason.UNSUPPORTED, "a sparse member")
        member: _tar.TarInfo = super()._proc_member(tarfile)  # type: ignore[misc]
        return member

    def _proc_gnusparse_00(self, *args: object) -> None:
        # A pax-described sparse member: version 1.0 reads an unbounded list of numbers from the data.
        raise HeaderRefused(SkipReason.UNSUPPORTED, "a sparse member")

    _proc_gnusparse_01 = _proc_gnusparse_00
    _proc_gnusparse_10 = _proc_gnusparse_00


_EXTENDED = frozenset({_tar.GNUTYPE_LONGNAME, _tar.GNUTYPE_LONGLINK, _tar.XHDTYPE, _tar.XGLTYPE, _tar.SOLARIS_XHDTYPE})


def open_tar(raw: IO[bytes], limits: Limits) -> tarfile.TarFile:
    """A tar archive, plain or compressed, read with :class:`SafeTarInfo` under ``limits``."""
    reader: type[SafeTarInfo] = SafeTarInfo
    if limits.max_header_bytes != SafeTarInfo.max_header_bytes:
        reader = type("SafeTarInfo", (SafeTarInfo,), {"max_header_bytes": limits.max_header_bytes})
    return tarfile.open(fileobj=raw, mode="r:*", tarinfo=reader)


def shown_name(name: str, limits: Limits = DEFAULT_LIMITS) -> str:
    """A member name as the coverage lists it: never empty, NUL written out, and cut when it is very long."""
    shown = name.replace("\x00", "\\x00") or "(unnamed member)"
    if len(shown) > limits.max_shown_name:
        shown = f"{shown[: limits.max_shown_name]}... ({len(name)} characters)"
    return shown


class _Stop(Exception):
    """Stop unpacking: the rest of the bundle is not read."""

    def __init__(self, reason: SkipReason) -> None:
        super().__init__(reason)
        self.reason = reason


def link_escapes(name: str, target: str) -> bool:
    """Whether a link member named ``name`` points outside the archive: an absolute target, or one whose
    ``..`` steps climb above the archive's root from the member's folder."""
    if not target or target.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", target):
        return True
    depth = len([part for part in name.replace("\\", "/").split("/")[:-1] if part not in ("", ".")])
    for part in target.replace("\\", "/").split("/"):
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        elif part not in ("", "."):
            depth += 1
    return False


_MAX_LINK_TARGET = 4096
"""The most bytes of a zip link's target read to check it (a path is at most 4096 bytes on Linux)."""


def zip_link_reason(bundle: zipfile.ZipFile, info: zipfile.ZipInfo) -> SkipReason:
    """Why a zip link member is refused: ``path_escape`` when its target leaves the archive, else ``symlink``.

    A zip link keeps its target as the member's data, not in a header as tar does, so the target is read (a few
    KiB at most) to check it. Info-ZIP's ``unzip`` creates the link; an escaping one reads or overwrites a file
    outside the add-on. A target that cannot be read is a plain refused link.
    """
    if info.flag_bits & 0x1 or info.file_size > _MAX_LINK_TARGET:
        return SkipReason.SYMLINK
    try:
        with bundle.open(info) as reader:
            target = reader.read(_MAX_LINK_TARGET + 1)
    except (zipfile.BadZipFile, EOFError, zlib.error, NotImplementedError, OSError, RuntimeError, ValueError):
        return SkipReason.SYMLINK
    if len(target) > _MAX_LINK_TARGET:
        return SkipReason.SYMLINK
    escapes = link_escapes(info.filename, target.decode("utf-8", errors="surrogateescape"))
    return SkipReason.PATH_ESCAPE if escapes else SkipReason.SYMLINK


class _Refuse(Exception):
    """Refuse one member and carry on."""

    def __init__(self, reason: SkipReason) -> None:
        super().__init__(reason)
        self.reason = reason


def unpack(archive: Path, target: Path, *, limits: Limits = DEFAULT_LIMITS) -> UnpackReport:
    """Unpack ``archive`` into the empty folder ``target``."""
    target = target.resolve(strict=True)
    if not target.is_dir():
        raise BundleError(f"not a folder: {target}")
    if any(target.iterdir()):
        raise BundleError(f"the scratch folder is not empty: {target}")
    with archive.open("rb") as raw:
        head = raw.read(4)
        raw.seek(0)
        if head in (b"PK\x03\x04", b"PK\x05\x06"):
            return _Unpacker(target, limits, "zip").zip(raw)
        try:
            tar = open_tar(raw, limits)
        except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
            raise BundleError(f"not a zip or tar archive: {archive}") from error
        with tar:
            return _Unpacker(target, limits, "tar").tar(tar, raw)


def scan_bundle(archive: Path, scratch: Path, *, limits: Limits = DEFAULT_LIMITS) -> ScanResult:
    """Unpack a bundle into ``scratch`` and inventory it, with every refused member in the coverage."""
    report = unpack(archive, scratch, limits=limits)
    return with_unpack_report(run_inventory(scratch, max_file_bytes=limits.max_file_bytes), report)


def with_unpack_report(result: ScanResult, report: UnpackReport) -> ScanResult:
    """``result`` with every member the unpack refused in its coverage, and whether the unpack completed."""
    skipped = tuple(sorted(result.coverage.skipped + report.skipped, key=lambda item: item.path))
    return replace(result, coverage=replace(result.coverage, skipped=skipped, complete=report.complete))


class _Unpacker:
    def __init__(self, target: Path, limits: Limits, format: str) -> None:
        self.target = target
        self.limits = limits
        self.format = format
        self.members = 0
        self.files = 0
        self.bytes = 0
        self.skipped: list[SkippedFile] = []
        self.written: set[str] = set()
        self.duplicates: set[str] = set()
        self.complete = True

    def report(self) -> UnpackReport:
        return UnpackReport(
            self.format,
            self.members,
            self.files,
            self.bytes,
            tuple(sorted(self.skipped, key=lambda item: item.path)),
            self.complete,
        )

    def stop(self, name: str, reason: SkipReason) -> UnpackReport:
        self.skipped.append(SkippedFile(shown_name(name, self.limits), reason))
        self.complete = False
        return self.report()

    # zip

    def zip(self, raw: BinaryIO) -> UnpackReport:
        try:
            bundle = zipfile.ZipFile(raw)
        except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError) as error:
            # NotImplementedError: a member that needs a newer zip version than the standard library reads.
            raise BundleError(f"not a readable zip archive: {error}") from error
        with bundle:
            for info in bundle.infolist():
                if self.members >= self.limits.max_members:
                    return self.stop(info.filename, SkipReason.LIMIT_REACHED)
                self.members += 1
                try:
                    self.zip_member(bundle, info)
                except _Refuse as refusal:
                    self.refuse(info.filename, refusal.reason)
                except _Stop as stop:
                    return self.stop(info.filename, stop.reason)
        return self.report()

    def zip_member(self, bundle: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
        parts = self.safe_parts(info.filename)
        # Unix-made zips carry the file type in the high bits; no type bits means a plain file.
        mode = info.external_attr >> 16 if info.create_system == 3 else 0
        if info.is_dir():
            self.make_folder(parts)
            return
        if stat.S_ISLNK(mode):
            raise _Refuse(zip_link_reason(bundle, info))
        if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
            raise _Refuse(SkipReason.DEVICE)
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise _Refuse(SkipReason.NOT_REGULAR)
        if info.flag_bits & 0x1:
            raise _Refuse(SkipReason.ENCRYPTED)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            raise _Refuse(SkipReason.UNSUPPORTED)
        if info.file_size > self.limits.max_file_bytes:
            raise _Refuse(SkipReason.TOO_LARGE)
        if info.file_size > self.limits.ratio_floor_bytes and (
            info.compress_size == 0 or info.file_size / info.compress_size > self.limits.max_ratio
        ):
            raise _Refuse(SkipReason.RATIO_EXCEEDED)
        if self.bytes + info.file_size > self.limits.max_total_bytes:
            raise _Stop(SkipReason.LIMIT_REACHED)

        def opener() -> IO[bytes]:
            return bundle.open(info)

        # ValueError: a local header offset that points before the archive ("negative seek value").
        self.write_file(
            parts, opener, (zipfile.BadZipFile, EOFError, zlib.error, NotImplementedError, OSError, ValueError)
        )

    # tar

    def tar(self, bundle: tarfile.TarFile, raw: BinaryIO) -> UnpackReport:
        while True:
            try:
                member = bundle.next()
            except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
                return self.stop(f"(after member {self.members})", _corrupt(error))
            if member is None:
                return self.report()
            if self.members >= self.limits.max_members:
                return self.stop(member.name, SkipReason.LIMIT_REACHED)
            self.members += 1
            try:
                self.tar_member(bundle, member)
            except _Refuse as refusal:
                self.refuse(member.name, refusal.reason)
            except _Stop as stop:
                return self.stop(member.name, stop.reason)
            # The next header sits after this member's data; reading it decompresses that far.
            following = member.offset_data + -(-member.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
            if following > self.limits.max_stream_bytes:
                return self.stop(member.name, SkipReason.LIMIT_REACHED)
            compressed = raw.tell()
            if following > self.limits.ratio_floor_bytes and following > compressed * self.limits.max_ratio:
                return self.stop(member.name, SkipReason.RATIO_EXCEEDED)

    def tar_member(self, bundle: tarfile.TarFile, member: tarfile.TarInfo) -> None:
        parts = self.safe_parts(member.name)
        if member.isdir():
            self.make_folder(parts)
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
        if member.size > self.limits.max_file_bytes:
            raise _Refuse(SkipReason.TOO_LARGE)
        if self.bytes + member.size > self.limits.max_total_bytes:
            raise _Stop(SkipReason.LIMIT_REACHED)

        def opener() -> IO[bytes]:
            reader = bundle.extractfile(member)
            if reader is None:
                raise _Refuse(SkipReason.NOT_REGULAR)
            return reader

        try:
            self.write_file(parts, opener, ())
        except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
            # A tar member's bytes are the stream itself: a read error means the rest is unreadable.
            raise _Stop(_corrupt(error)) from error

    # shared

    def safe_parts(self, name: str) -> list[str]:
        """The path components of a member name, or a refusal."""
        reason, parts = member_parts(name, self.limits)
        if reason is not None:
            raise _Refuse(reason)
        return parts

    def make_folder(self, parts: list[str]) -> None:
        """Create each folder of ``parts`` under the target, refusing anything that is not a folder."""
        current = self.target
        for part in parts:
            current = current / part
            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                if not stat.S_ISDIR(os.lstat(current).st_mode):
                    raise _Refuse(SkipReason.DUPLICATE_NAME) from None

    def write_file(
        self, parts: list[str], opener: Callable[[], IO[bytes]], errors: tuple[type[BaseException], ...]
    ) -> None:
        relative = "/".join(parts)
        if relative in self.duplicates:
            raise _Refuse(SkipReason.DUPLICATE_NAME)
        if relative in self.written:
            # Two members claim one path. Keep neither: extractors disagree on which one wins.
            path = self.target.joinpath(*parts)
            size = os.lstat(path).st_size
            os.unlink(path)
            self.written.discard(relative)
            self.files -= 1
            self.bytes -= size
            self.duplicates.add(relative)
            raise _Refuse(SkipReason.DUPLICATE_NAME)
        self.make_folder(parts[:-1])
        path = self.target.joinpath(*parts)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except FileExistsError:
            raise _Refuse(SkipReason.DUPLICATE_NAME) from None
        written = 0
        try:
            with os.fdopen(descriptor, "wb") as out, opener() as reader:
                while chunk := reader.read(_CHUNK):
                    written += len(chunk)
                    if written > self.limits.max_file_bytes:
                        raise _Refuse(SkipReason.TOO_LARGE)
                    if self.bytes + written > self.limits.max_total_bytes:
                        raise _Stop(SkipReason.LIMIT_REACHED)
                    out.write(chunk)
        except (_Refuse, _Stop):
            os.unlink(path)
            raise
        except errors as error:
            os.unlink(path)
            raise _Refuse(_corrupt(error)) from error
        except BaseException:
            os.unlink(path)
            raise
        self.written.add(relative)
        self.files += 1
        self.bytes += written

    def refuse(self, name: str, reason: SkipReason) -> None:
        name = shown_name(name, self.limits)
        if reason is SkipReason.DUPLICATE_NAME:
            parts = [part for part in name.split("/") if part not in ("", ".")]
            name = "/".join(parts)
            if any(item.path == name and item.reason is reason for item in self.skipped):
                return
        self.skipped.append(SkippedFile(name, reason))


def member_parts(name: str, limits: Limits = DEFAULT_LIMITS) -> tuple[SkipReason | None, list[str]]:
    """The path components of an archive member name, or the reason it is refused."""
    if "\x00" in name or "\\" in name:
        return SkipReason.UNSAFE_NAME, []
    if name.startswith("/") or _DRIVE.match(name):
        return SkipReason.ABSOLUTE_PATH, []
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        return SkipReason.PATH_ESCAPE, []
    if not parts or len(parts) > limits.max_depth:
        return SkipReason.UNSAFE_NAME, []
    if any(len(part.encode("utf-8", errors="surrogateescape")) > limits.max_component_bytes for part in parts):
        return SkipReason.UNSAFE_NAME, []
    return None, parts


def _corrupt(error: BaseException) -> SkipReason:
    if isinstance(error, HeaderRefused):
        return error.reason
    return SkipReason.UNSUPPORTED if isinstance(error, NotImplementedError) else SkipReason.CORRUPT
