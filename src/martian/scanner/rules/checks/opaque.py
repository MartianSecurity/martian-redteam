"""Opaque content checks (MartianSecurity/martian-notes#424): bytecode, archives, documents and binaries.

Published bypasses put the payload where a scanner does not look. These checks are structural
facts (level 2) about such files. They read headers and names only: bytecode is never
unmarshalled or run, a binary is never executed, and an archive is opened only by the pipeline,
in memory and with caps (``martian.scanner.bundle.nested``), so its members are scanned like any
other file and cited as ``<archive>!/<member>``.

- Python bytecode (``.pyc``) is matched to its source by name. Without a source it is reported as
  such. With one, the source size or hash recorded in the bytecode header is compared with the
  source: a difference is reported as a mismatch, and agreement as bytecode beside its source,
  because the header can be forged and the code itself is not compared.
- Other compiled bytecode (Java classes, WebAssembly) is reported as not inspected.
- An executable binary (ELF, Mach-O, PE) is reported; a packer marker (UPX) or an archive appended
  to the binary (a self-extracting archive) is reported as well.
- An archive the pipeline could not open, or opened only in part, is reported from the coverage.
- An archive or document member that is a script, bytecode, binary, nested archive or macro
  project is reported at its path inside the archive.
- A document no stage reads (PDF, legacy Office) is reported from the coverage.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.model import FileKind, SkipReason
from martian.scanner.rules.model import Match, Rule, RuleContext, ScanFile

_CACHE_NAME = re.compile(r"^(?P<module>[^.]+)\.[^.]+(?:\.opt-\d+)?\.pyc$")
_PACKER_MARKERS = (b"UPX!", b"UPX0", b"UPX1", b"MPRESS1", b"MPRESS2", b".aspack", b"PEC2")
_APPENDED_ARCHIVE = (b"PK\x03\x04", b"PK\x05\x06", b"7z\xbc\xaf\x27\x1c", b"Rar!\x1a\x07")
_MACRO_MEMBER = re.compile(r"(?:^|/)(?:vbaProject\.bin|vbaData\.xml|activeX\d*\.bin|oleObject\d*\.bin)$", re.I)
_CARRIER_REASONS = frozenset({SkipReason.BINARY, SkipReason.BYTECODE, SkipReason.NESTED_ARCHIVE, SkipReason.DOCUMENT})


def pyc_without_source(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, state in _python_bytecode(context):
        if state == "no_source":
            yield Match(item.path, EvidenceLevel.STRUCTURAL)


def pyc_source_mismatch(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, state in _python_bytecode(context):
        if state.startswith("mismatch:"):
            yield Match(item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} {state[9:]}")


def pyc_beside_source(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, state in _python_bytecode(context):
        if state.startswith("beside:"):
            yield Match(item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} {state[7:]}")


def compiled_bytecode(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.all_files:
        if item.opaque is SkipReason.BYTECODE and not _is_python_bytecode(item):
            yield Match(item.path, EvidenceLevel.STRUCTURAL)


def binaries(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.all_files:
        if item.opaque is SkipReason.BINARY:
            yield Match(
                item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} Format: {_format(item.data)}."
            )


def packed_binaries(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.all_files:
        if item.opaque is not SkipReason.BINARY:
            continue
        found: list[str] = []
        markers = sorted({marker.decode("ascii", "replace") for marker in _PACKER_MARKERS if marker in item.data})
        if markers:
            found.append(f"packer markers {', '.join(markers)}")
        appended = [offset for marker in _APPENDED_ARCHIVE if (offset := item.data.find(marker, 4)) > 0]
        if appended:
            found.append(f"an archive starting at byte {min(appended)}")
        if found:
            yield Match(item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} Found {'; '.join(found)}.")


def archives_not_opened(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.coverage.not_inspected:
        if item.reason is SkipReason.NESTED_ARCHIVE:
            yield Match(item.path, EvidenceLevel.STRUCTURAL)


_ESCAPES = (SkipReason.PATH_ESCAPE, SkipReason.ABSOLUTE_PATH)


def archive_members_escape(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """An archive in the scan holding members whose path, or link target, leaves it; once per archive."""
    counts: dict[str, int] = {}
    for item in context.coverage.skipped:
        if item.reason in _ESCAPES and "!/" in item.path:
            archive = item.path.split("!/", 1)[0]
            counts[archive] = counts.get(archive, 0) + 1
    for archive, count in sorted(counts.items()):
        yield Match(archive, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} Members refused: {count}.")


def archive_members(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.all_files:
        if item.container is None or _MACRO_MEMBER.search(item.path):
            continue
        if item.kind is FileKind.SCRIPT or item.opaque in _CARRIER_REASONS:
            what = item.opaque.value.replace("_", " ") if item.opaque is not None else "script"
            yield Match(item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} The member is a {what}.")


def document_macros(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.all_files:
        if item.container is not None and _MACRO_MEMBER.search(item.path):
            yield Match(item.path, EvidenceLevel.STRUCTURAL)


def image_trailing_data(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A PNG or JPEG image that carries data after the marker that ends the image. A viewer shows the
    image and ignores the rest; a script can read it back (MartianSecurity/martian-notes#515)."""
    for item in context.all_files:
        if item.opaque is not SkipReason.DATA:
            continue
        extra = _after_image(item.data)
        if extra:
            yield Match(
                item.path, EvidenceLevel.STRUCTURAL, message=f"{rule.meta.message} Bytes after the end: {extra}."
            )


def _after_image(data: bytes) -> int:
    """How many bytes follow the end of a PNG (its IEND chunk) or a JPEG (its last end-of-image marker);
    zero for other data and for padding of zero bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        position = 8
        while position + 12 <= len(data):
            length = int.from_bytes(data[position : position + 4], "big")
            kind = data[position + 4 : position + 8]
            position += 12 + length
            if kind == b"IEND":
                return len(data[position:].rstrip(b"\x00"))
        return 0
    if data.startswith(b"\xff\xd8\xff"):
        end = data.rfind(b"\xff\xd9")
        return len(data[end + 2 :].rstrip(b"\x00")) if end != -1 else 0
    return 0


def documents_not_inspected(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item in context.coverage.not_inspected:
        if item.reason is SkipReason.DOCUMENT:
            yield Match(item.path, EvidenceLevel.STRUCTURAL)


# Python bytecode


def _is_python_bytecode(item: ScanFile) -> bool:
    return PurePosixPath(item.path).suffix.lower() in (".pyc", ".pyo") and item.data[2:4] == b"\r\n"


def _python_bytecode(context: RuleContext) -> Iterator[tuple[ScanFile, str]]:
    """Each ``.pyc`` file with its state: ``no_source``, ``mismatch:<detail>`` or ``beside:<detail>``."""
    by_path = {item.path: item for item in context.all_files}
    for item in context.all_files:
        if item.opaque is not SkipReason.BYTECODE or not _is_python_bytecode(item):
            continue
        source = by_path.get(_source_path(item.path))
        if source is None:
            yield item, "no_source"
        else:
            yield item, _compare(item.data, source.data)


def _source_path(path: str) -> str:
    pure = PurePosixPath(path)
    if pure.parent.name == "__pycache__":
        found = _CACHE_NAME.match(pure.name)
        module = found.group("module") if found else pure.name.split(".", 1)[0]
        return str(pure.parent.parent / f"{module}.py")
    return str(pure.with_suffix(".py"))


def _compare(bytecode: bytes, source: bytes) -> str:
    """Compare a bytecode header with its source, without reading the code it holds."""
    if len(bytecode) < 16:
        return "beside:The bytecode header is too short to compare with the source."
    magic = int.from_bytes(bytecode[0:2], "little")
    if magic < 3390:  # before Python 3.7 the header has no flags field
        if magic >= 3210 and len(bytecode) >= 12:
            recorded = int.from_bytes(bytecode[8:12], "little")
            return _size_state(recorded, len(source))
        return "beside:The bytecode is from a Python version whose header records no source size."
    flags = int.from_bytes(bytecode[4:8], "little")
    if flags & 0x1:
        if bytecode[0:4] != importlib.util.MAGIC_NUMBER:
            return "beside:The bytecode records a source hash for another Python version; it was not compared."
        expected = importlib.util.source_hash(source)
        if bytecode[8:16] != expected:
            return "mismatch:The source hash recorded in the bytecode header differs from the hash of the source."
        return "beside:The source hash recorded in the bytecode header matches the source."
    return _size_state(int.from_bytes(bytecode[12:16], "little"), len(source))


def _size_state(recorded: int, actual: int) -> str:
    if recorded != actual & 0xFFFFFFFF:
        return f"mismatch:The bytecode header records a source of {recorded} bytes; the source is {actual} bytes."
    return f"beside:The bytecode header records a source of {recorded} bytes, the size of the source."


def _format(data: bytes) -> str:
    if data.startswith(b"\x7fELF"):
        return "ELF"
    if data.startswith(b"MZ"):
        return "PE (Windows)"
    if data.startswith(b"\xca\xfe\xba\xbe"):
        return "Mach-O universal"
    return "Mach-O"
