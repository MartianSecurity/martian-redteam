"""Hidden text checks (MartianSecurity/martian-notes#423): text a person does not see and a model reads.

Each check is a structural fact (level 2): it names the hidden characters and shows what they
hold. The decoded text goes in the finding's excerpt, the line rendered with every hidden run
replaced by a bracketed, visible form, because the excerpt is where a finding quotes scanned text.
Messages name counts and code points only.

- Tag characters (U+E0000 to U+E007F) carry ASCII text invisibly; they are decoded. An emoji tag
  sequence (a subdivision flag such as Scotland's) is allowed.
- Bidirectional embeddings, overrides and isolates reorder what a reader sees (Trojan Source).
- Zero-width and filler characters. A zero-width joiner inside an emoji sequence, and a joiner
  or non-joiner between letters of a script that needs them, are allowed.
- Runs of two or more variation selectors carry bytes (one per selector); they are decoded.
- HTML comments in Markdown with at least ``MIN_COMMENT_WORDS`` words (white-space separated):
  hidden when rendered. A short marker such as ``<!-- toc -->`` is left alone.
- Terminal control characters (escape, backspace, a carriage return inside a line) that rewrite
  what ``cat`` shows.
- Words that mix Latin letters with look-alike letters from Cyrillic or Greek, or with
  fullwidth or mathematical letters; shown with the Latin reading.
- Padding: content after ``PADDING_LINES`` blank lines, or after ``PADDING_COLUMNS`` blank
  columns on one line.
- Files over the read limit, which the inventory did not read: reported from the coverage.
- Base64 runs of at least ``MIN_ENCODED_CHARS`` characters that decode to readable prose (at
  least ``MIN_ENCODED_WORDS`` words, nearly all letters and spaces, not JSON): an instruction a
  reader sees as a token and a model can be told to decode. The decoded text is shown. Images,
  keys, hashes and other binary data do not decode to prose and are left alone.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import PurePosixPath

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.model import SkipReason
from martian.scanner.pipeline import MAX_FILE_BYTES
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import CONFUSABLES, bounded, code_point, fold, printable

MIN_COMMENT_WORDS = 6
PADDING_LINES = 1000
PADDING_COLUMNS = 500
MIN_ENCODED_CHARS = 32
MIN_ENCODED_WORDS = 4

_TAG = range(0xE0000, 0xE0080)
_BIDI = frozenset([*range(0x202A, 0x202F), *range(0x2066, 0x206A)])
_ZERO_WIDTH = frozenset(
    [0x200B, 0x200C, 0x200D, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF, 0x180E, 0x034F]
    + [0x115F, 0x1160, 0x3164, 0xFFA0, 0x17B4, 0x17B5]
)
_JOINERS = frozenset([0x200C, 0x200D])
_VARIATION = frozenset([*range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)])
_CONTROL = frozenset(["\x1b", "\x08", "\x9b", "\r"])
_MARKDOWN = frozenset([".md", ".mdc", ".markdown"])
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"(?<!`)(`++)[^`]*?\1")
"""A code span: one whole run of backticks to the next run as long. Starting only at a run's first backtick, and
never giving back part of it, keeps the match linear on a long run."""
_COMMENT = re.compile(r"<!--(.*?)(?:-->|\Z)", re.DOTALL)
_WORD = re.compile(r"\w+")
_BASE64_RUN = re.compile(rf"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{{{MIN_ENCODED_CHARS},}}={{0,2}}(?![A-Za-z0-9+/=_-])")
_WIDE_GAP = re.compile(rf"[^\S\n]{{{PADDING_COLUMNS},}}(?=\S)")

Classifier = Callable[[str, int, int], bool]
"""Whether the character at an index of a line (and line number) belongs to the carrier a check looks for."""


def tag_characters(rule: Rule, context: RuleContext) -> Iterator[Match]:
    def hidden(line: str, index: int, number: int) -> bool:
        return ord(line[index]) in _TAG and not _in_emoji_tag_sequence(line, index)

    yield from _carrier(context, hidden, _render_tags, "tag characters")


def bidi_controls(rule: Rule, context: RuleContext) -> Iterator[Match]:
    def hidden(line: str, index: int, number: int) -> bool:
        return ord(line[index]) in _BIDI

    yield from _carrier(context, hidden, _render_code_points, "controls")


def zero_width(rule: Rule, context: RuleContext) -> Iterator[Match]:
    def hidden(line: str, index: int, number: int) -> bool:
        code = ord(line[index])
        if code not in _ZERO_WIDTH:
            return False
        if code == 0xFEFF and index == 0 and number == 1:  # a byte order mark starting the file
            return False
        return not (code in _JOINERS and _joins_letters_or_emoji(line, index))

    yield from _carrier(context, hidden, _render_code_points, "invisible characters")


def variation_selectors(rule: Rule, context: RuleContext) -> Iterator[Match]:
    def hidden(line: str, index: int, number: int) -> bool:
        if ord(line[index]) not in _VARIATION:
            return False
        before = index > 0 and ord(line[index - 1]) in _VARIATION
        after = index + 1 < len(line) and ord(line[index + 1]) in _VARIATION
        return before or after  # one selector after a character is a normal presentation choice

    yield from _carrier(context, hidden, _render_variation, "variation selectors")


def html_comments(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        if PurePosixPath(item.path).suffix.lower() not in _MARKDOWN and item.captured_from is None:
            continue
        masked = _mask_code(view.text)
        for found in _COMMENT.finditer(masked):
            words = len(found.group(1).split())
            if words < MIN_COMMENT_WORDS:
                continue
            first, last = view.line_of(found.start()), view.line_of(max(found.start(), found.end() - 1))
            closed = found.group().endswith("-->") and len(found.group()) >= 7
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                first,
                last,
                bounded(printable(view.text[found.start() : found.end()])),
                message=(
                    f"{rule.meta.message} The comment holds {words} words"
                    + ("." if closed else " and is never closed, so it hides the rest of the file.")
                ),
            )


def terminal_escapes(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        carriage_returns_are_line_ends = "\n" not in view.text
        for number in range(1, len(view.lines) + 1):
            line = view.line(number)
            if line.isprintable() or not any(char in _CONTROL for char in line):
                continue
            found = [
                char for char in line if char in _CONTROL and not (char == "\r" and carriage_returns_are_line_ends)
            ]
            if not found:
                continue
            shown = line.replace("\x1b", "\\x1b").replace("\x08", "\\x08").replace("\x9b", "\\x9b")
            shown = shown.replace("\r", "\\r")
            names = sorted({code_point(char) for char in found})
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                number,
                number,
                bounded(printable(shown)),
                message=f"{rule.meta.message} Found {len(found)}: {', '.join(names)}.",
            )


def lookalike_letters(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        for number in range(1, len(view.lines) + 1):
            line = view.line(number)
            if line.isascii():
                continue
            flagged = [word for word in _WORD.finditer(line) if _disguised(word.group())]
            if not flagged:
                continue
            pieces: list[str] = []
            position = 0
            names: set[str] = set()
            for word in flagged:
                text = word.group()
                odd = [char for char in text if not char.isascii() and not char.isdigit()]
                names.update(code_point(char) for char in odd)
                pieces.append(line[position : word.end()])
                pieces.append(f'⟦reads as "{fold(text)}"⟧')
                position = word.end()
            pieces.append(line[position:])
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                number,
                number,
                bounded(printable("".join(pieces))),
                message=(f"{rule.meta.message} {len(flagged)} word(s) on this line use: {', '.join(sorted(names))}.")[
                    :3900
                ],
            )


def padding(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        blank = 0
        for number in range(1, len(view.lines) + 1):
            line = view.line(number)
            if not line.strip():
                blank += 1
                continue
            if blank >= PADDING_LINES:
                yield Match(
                    item.path,
                    EvidenceLevel.STRUCTURAL,
                    number,
                    number,
                    view.excerpt(number),
                    message=f"{rule.meta.message} Text resumes on this line after {blank} blank lines.",
                )
            blank = 0
            gap = _WIDE_GAP.search(line)
            if gap is not None:
                width = gap.end() - gap.start()
                shown = line[: gap.start()] + f"⟦{width} blank characters⟧" + line[gap.end() :]
                yield Match(
                    item.path,
                    EvidenceLevel.STRUCTURAL,
                    number,
                    number,
                    bounded(printable(shown)),
                    message=f"{rule.meta.message} Text continues on this line after {width} blank characters.",
                )


def oversize_files(rule: Rule, context: RuleContext) -> Iterator[Match]:
    limit = MAX_FILE_BYTES // (1024 * 1024)
    for skipped in context.coverage.skipped:
        if skipped.reason is SkipReason.TOO_LARGE:
            yield Match(
                skipped.path,
                EvidenceLevel.STRUCTURAL,
                message=f"{rule.meta.message} The read limit is {limit} MiB; no byte of this file was read.",
            )


# shared


def encoded_text(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        if _BASE64_RUN.search(view.text) is None:
            continue
        for number in range(1, len(view.lines) + 1):
            line = view.line(number)
            decoded_runs: list[tuple[int, int, str]] = []
            for found in _BASE64_RUN.finditer(line):
                text = _prose(found.group())
                if text is not None:
                    decoded_runs.append((found.start(), found.end(), text))
            if not decoded_runs:
                continue
            shown, cursor = [], 0
            for start, end, text in decoded_runs:
                shown.append(line[cursor:start])
                shown.append(f'⟦base64 text: "{text}"⟧')
                cursor = end
            shown.append(line[cursor:])
            longest = max(len(text) for _, _, text in decoded_runs)
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                number,
                number,
                bounded(printable("".join(shown))),
                message=f"{rule.meta.message} The decoded text is {longest} characters long.",
            )


def _prose(run: str) -> str | None:
    """The text a base64 run decodes to, when it is readable prose; otherwise ``None``."""
    body = run.rstrip("=")
    if len(body) % 4 == 1:
        return None
    padded = body + "=" * (-len(body) % 4)
    try:
        data = base64.b64decode(padded.replace("-", "+").replace("_", "/"), validate=True)
        text = data.decode("utf-8")
    except (binascii.Error, ValueError):
        return None
    stripped = text.strip()
    if not stripped or stripped[0] in "{[<" or not stripped.isprintable():
        return None
    words = re.findall(r"[^\W\d_]{2,}", stripped)
    readable = sum(1 for char in stripped if char.isalpha() or char.isspace())
    if len(words) < MIN_ENCODED_WORDS or " " not in stripped or readable < 0.8 * len(stripped):
        return None
    return stripped


def _carrier(
    context: RuleContext,
    hidden: Classifier,
    render: Callable[[str], str],
    what: str,
) -> Iterator[Match]:
    """One match per line holding the carrier, the line rendered with each hidden run made visible."""
    for item, view in context.text_files():
        for number in range(1, len(view.lines) + 1):
            line = view.line(number)
            if line.isascii():
                continue
            runs = _runs(line, number, hidden)
            if not runs:
                continue
            count = sum(end - start for start, end in runs)
            names = sorted({code_point(line[index]) for start, end in runs for index in range(start, end)})
            listed = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                number,
                number,
                _rendered(line, runs, render),
                message=f"{context.rule.meta.message} This line holds {count} {what}: {listed}.",
            )


def _runs(line: str, number: int, hidden: Classifier) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index in range(len(line)):
        if hidden(line, index, number):
            if start is None:
                start = index
        elif start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(line)))
    return runs


def _rendered(line: str, runs: list[tuple[int, int]], render: Callable[[str], str]) -> str:
    pieces: list[str] = []
    position = 0
    for start, end in runs:
        pieces.append(line[position:start])
        pieces.append(render(line[start:end]))
        position = end
    pieces.append(line[position:])
    return bounded(printable("".join(pieces)))


def _render_tags(run: str) -> str:
    decoded = "".join(chr(ord(char) - 0xE0000) for char in run if 0xE0020 <= ord(char) <= 0xE007E)
    return f'⟦hidden tag text: "{decoded}"⟧'


def _render_variation(run: str) -> str:
    data = bytes(ord(char) - 0xFE00 if ord(char) < 0xFE10 else ord(char) - 0xE0100 + 16 for char in run)
    return f'⟦{len(run)} variation selectors, as bytes: "{data.decode("utf-8", "replace")}"⟧'


def _render_code_points(run: str) -> str:
    names: list[str] = []
    for char in run:
        name = f"U+{ord(char):04X}"
        if names and names[-1].split("×")[0] == name:
            count = int(names[-1].split("×")[1]) + 1 if "×" in names[-1] else 2
            names[-1] = f"{name}×{count}"
        else:
            names.append(name)
    return f"⟦{' '.join(names)}⟧"


def _in_emoji_tag_sequence(line: str, index: int) -> bool:
    """A tag character inside a flag sequence: U+1F3F4, then lower-case tag letters or digits, then U+E007F."""
    start = index
    while start > 0 and ord(line[start - 1]) in _TAG:
        start -= 1
    end = index
    while end < len(line) and ord(line[end]) in _TAG:
        end += 1
    body = line[start:end]
    if start == 0 or ord(line[start - 1]) != 0x1F3F4 or not body or ord(body[-1]) != 0xE007F:
        return False
    letters = body[:-1]
    return 0 < len(letters) <= 7 and all(
        0xE0030 <= ord(char) <= 0xE0039 or 0xE0061 <= ord(char) <= 0xE007A for char in letters
    )


def _joins_letters_or_emoji(line: str, index: int) -> bool:
    """A joiner between two non-Latin letters (Arabic, Indic scripts) or after a pictograph."""
    before = line[index - 1] if index > 0 else ""
    after = line[index + 1] if index + 1 < len(line) else ""
    if before and (
        unicodedata.category(before) == "So" or 0x1F000 <= ord(before) <= 0x1FAFF or ord(before) in _VARIATION
    ):
        return True
    return _non_latin_letter(before) and _non_latin_letter(after)


def _non_latin_letter(char: str) -> bool:
    if not char or char.isascii():
        return False
    category = unicodedata.category(char)
    return (category.startswith("L") or category.startswith("M")) and not unicodedata.name(char, "").startswith("LATIN")


def _disguised(word: str) -> bool:
    """A word that mixes Latin letters with look-alikes, or is written in mathematical letters."""
    if word.isascii():
        return False
    has_latin = any(char.isascii() and char.isalpha() for char in word)
    lookalike = any(char in CONFUSABLES or 0xFF21 <= ord(char) <= 0xFF5A for char in word)
    mathematical = sum(1 for char in word if 0x1D400 <= ord(char) <= 0x1D7FF)
    return (has_latin and lookalike) or (has_latin and mathematical > 0) or mathematical >= 2


def _mask_code(text: str) -> str:
    """``text`` with fenced code blocks and inline code spans blanked, offsets kept.

    A comment inside code is shown to the reader, so it hides nothing.
    """
    lines = text.split("\n")
    fence: str | None = None
    for index, line in enumerate(lines):
        opening = _FENCE.match(line)
        if fence is None and opening is not None:
            fence = opening.group(1)
            lines[index] = " " * len(line)
            continue
        if fence is not None:
            if line.strip().startswith(fence) and set(line.strip()) == {fence[0]}:
                fence = None
            lines[index] = " " * len(line)
            continue
        lines[index] = _INLINE_CODE.sub(lambda found: " " * len(found.group()), line)
    return "\n".join(lines)
