"""Text views of scanned files for the rules: lines, excerpts and a normalised form for matching.

A scanned file is decoded as UTF-8 with ``surrogateescape``, so every byte survives and a byte
that is not UTF-8 never stops a rule. Lines are split on ``\\n`` and numbered from 1, the way
``SourceFile`` numbers them.

``fold`` is the normalised form pattern rules match against, close to what a model reads: tag
characters that spell ASCII are decoded to it, other invisible characters (zero-width,
bidirectional controls, variation selectors) are removed, letters that look like Latin letters
are mapped to them, and every other character is put through NFKC. A command
split with a zero-width space, written with a Cyrillic ``с`` or in fullwidth letters therefore
still matches. Folding keeps every line break, so lines in the folded text are the original lines.
Excerpts always quote the original text.
"""

from __future__ import annotations

import bisect
import unicodedata
from functools import cached_property

from martian.scanner.findings.model import MAX_EXCERPT

INVISIBLE: frozenset[int] = frozenset(
    [0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180E, 0x3164, 0xFEFF, 0xFFA0]
    + list(range(0x200B, 0x2010))  # zero-width space, joiners, LRM, RLM
    + list(range(0x202A, 0x202F))  # bidirectional embeddings and overrides
    + list(range(0x2060, 0x2070))  # word joiner, invisible operators, isolates, deprecated formats
    + list(range(0xFE00, 0xFE10))  # variation selectors
    + list(range(0xE0000, 0xE0080))  # tag characters
    + list(range(0xE0100, 0xE01F0))  # variation selectors supplement
)
"""Code points that render as nothing. ``fold`` drops them (and decodes tag characters) before a pattern is matched."""

CONFUSABLES: dict[str, str] = {
    # Cyrillic letters drawn like Latin ones.
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c",
    "т": "t", "у": "y", "х": "x", "ѕ": "s", "і": "i", "ї": "i", "ј": "j", "ԁ": "d", "ԛ": "q", "ԝ": "w",
    "һ": "h", "ӏ": "l", "ү": "y", "ɡ": "g",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "Ѕ": "S", "І": "I", "Ј": "J", "Ү": "Y", "Ԁ": "D", "Ԛ": "Q", "Ԝ": "W",
    # Greek letters drawn like Latin ones.
    "ο": "o", "ν": "v", "α": "a", "ι": "i", "κ": "k", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}  # fmt: skip
"""Letters from other scripts that a reader takes for a Latin letter, with that letter."""


_FOLD_TABLE: dict[int, str | None] = (
    {code: None for code in INVISIBLE}
    | {ord(char): latin for char, latin in CONFUSABLES.items()}
    | {code: chr(code - 0xE0000) for code in range(0xE0020, 0xE007F)}
)


def fold(text: str) -> str:
    """The normalised form of ``text`` that pattern rules match against.

    Line breaks are kept where they are (no character folds to or from ``\n``), so a line number
    in the folded text is the line number in the original.
    """
    if text.isascii():
        return text
    return unicodedata.normalize("NFKC", text.translate(_FOLD_TABLE))


def printable(text: str) -> str:
    """``text`` safe to put in a finding: lone surrogates (bytes that were not UTF-8) become U+FFFD."""
    return text.encode("utf-8", "replace").decode("utf-8") if not text.isascii() else text


def bounded(text: str) -> str:
    """At most ``MAX_EXCERPT`` characters, marked with an ellipsis when cut."""
    return text if len(text) <= MAX_EXCERPT else text[: MAX_EXCERPT - 1] + "…"


def code_point(char: str) -> str:
    """``U+200B ZERO WIDTH SPACE``: the code point and its Unicode name."""
    name = unicodedata.name(char, "")
    return f"U+{ord(char):04X} {name}".rstrip()


class TextView:
    """One scanned file as text, read from the bytes the inventory read."""

    def __init__(self, path: str, data: bytes) -> None:
        self.path = path
        self.data = data

    @cached_property
    def text(self) -> str:
        return self.data.decode("utf-8", "surrogateescape")

    @cached_property
    def lines(self) -> list[str]:
        """The lines without their ``\\n``; a trailing ``\\r`` is kept."""
        return self.text.split("\n")

    @cached_property
    def folded_text(self) -> str:
        """``text`` normalised by ``fold``: same lines, folded characters."""
        return fold(self.text)

    @cached_property
    def folded_lines(self) -> list[str]:
        return self.folded_text.split("\n")

    def folded(self, number: int) -> str:
        """The normalised form of line ``number`` (1-based), without its line ending."""
        return self.folded_lines[number - 1].removesuffix("\r")

    def line_index(self, folded: bool) -> list[int]:
        """The offset where each line starts, in ``text`` or in ``folded_text``."""
        if folded:
            return self._folded_starts
        return self._starts

    @cached_property
    def _starts(self) -> list[int]:
        return _line_starts(self.text)

    @cached_property
    def _folded_starts(self) -> list[int]:
        return self._starts if self.folded_text is self.text else _line_starts(self.folded_text)

    def line(self, number: int) -> str:
        """Line ``number`` (1-based) without its line ending."""
        return self.lines[number - 1].removesuffix("\r")

    def excerpt(self, start: int, end: int | None = None) -> str:
        """Lines ``start`` to ``end`` as quoted text, bounded and safe to serialise."""
        last = start if end is None else end
        parts: list[str] = []
        size = 0
        for number in range(start, last + 1):
            parts.append(self.line(number))
            size += len(parts[-1]) + 1
            if size > MAX_EXCERPT:
                break
        return bounded(printable("\n".join(parts)))

    def line_of(self, index: int, *, folded: bool = False) -> int:
        """The 1-based line of the character at ``index`` in ``text`` (or ``folded_text``)."""
        return bisect.bisect_right(self.line_index(folded), index)


def _line_starts(text: str) -> list[int]:
    starts = [0]
    position = text.find("\n")
    while position != -1:
        starts.append(position + 1)
        position = text.find("\n", position + 1)
    return starts
