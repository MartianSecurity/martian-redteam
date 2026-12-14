"""Line-level access to a file's original bytes, so every reference gets a span into them.

Each line is decoded with ``surrogateescape``, so a character index converts back to the exact
byte offset even where the file is not valid UTF-8.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from martian.scanner.artifacts import SourceFile, Span


@dataclass(frozen=True)
class Line:
    number: int
    """1-based."""
    start: int
    """Byte offset of the line's first byte."""
    text: str


class Located:
    """A file split into lines, with conversions from character positions to spans."""

    def __init__(self, source: SourceFile) -> None:
        self.source = source
        lines: list[Line] = []
        offset = 0
        for number, raw in enumerate(source.data.split(b"\n"), start=1):
            text = raw.decode("utf-8", errors="surrogateescape")
            lines.append(Line(number, offset, text.removesuffix("\r")))
            offset += len(raw) + 1
        self.lines = tuple(lines)

    def __iter__(self) -> Iterator[Line]:
        return iter(self.lines)

    def span(self, line: Line, start: int, end: int) -> Span:
        """The span of ``line.text[start:end]``."""
        begin = line.start + _bytes(line.text[:start])
        return self.source.span(begin, begin + _bytes(line.text[start:end]))

    def line_span(self, line: Line) -> Span:
        return self.span(line, 0, len(line.text))

    def find(self, needle: str, *, within: Span | None = None) -> Span | None:
        """The first occurrence of ``needle`` in the file, or inside ``within``. ``None`` when absent."""
        if not needle:
            return None
        encoded = needle.encode("utf-8", errors="surrogateescape")
        begin, end = (within.start_offset, within.end_offset) if within is not None else (0, len(self.source.data))
        at = self.source.data.find(encoded, begin, end)
        if at < 0:
            return None
        return self.source.span(at, at + len(encoded))

    def position(self, offset: int) -> tuple[Line, int]:
        """The line holding byte ``offset`` and the character index of the offset within it."""
        low, high = 0, len(self.lines) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self.lines[middle].start <= offset:
                low = middle
            else:
                high = middle - 1
        line = self.lines[low]
        prefix = self.source.data[line.start : offset].decode("utf-8", errors="surrogateescape")
        return line, min(len(prefix), len(line.text))

    def first_line(self) -> Span:
        return self.line_span(self.lines[0])


def _bytes(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogateescape"))
