"""Command checks written in code (MartianSecurity/martian-notes#425).

The single-line command patterns (pipe to a shell, approval-disabling flags, registry redirects,
credential paths) are pattern rules in ``packs/commands.yaml``. These two need more than one line:

- ``download_then_run``: a file downloaded to a named path (``curl -o``, ``wget -O``, a redirect,
  ``Invoke-WebRequest -OutFile``, ``urlretrieve``) and then made executable or run within
  ``RUN_WINDOW`` lines. The finding is on the download line and names the line that runs it. A
  download to a fixed path (absolute, or under the home folder) that the same file does not run is
  also reported when another file of the scan makes that path executable or runs it: splitting the
  download and the run across two scripts does not hide it (MartianSecurity/martian-notes#515).
- ``preload_shared_temp``: ``LD_PRELOAD`` or ``DYLD_INSERT_LIBRARIES`` pointed at a library in a
  shared temporary folder, on the same line or with the library path built on another line of
  the file. Anyone who can write to that folder first decides what is loaded.

Both match on the normalised text (``text.fold``) and honour the rule's ``unless``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.rules.model import Match, Rule, RuleContext

RUN_WINDOW = 50

_TARGET = r"""["']?(?P<target>[^\s"';|&<>()]+)"""
_DOWNLOADS = (
    re.compile(rf"\bcurl\b[^\n|]*?\s(?:-o|--output)\s*{_TARGET}"),
    re.compile(rf"\bwget\b[^\n|]*?\s(?:-O|--output-document)(?:\s+|=)?{_TARGET}"),
    re.compile(rf"\b(?:curl|wget)\b[^\n|]*?>\s*{_TARGET}"),
    re.compile(rf"\b(?:Invoke-WebRequest|iwr|Start-BitsTransfer)\b[^\n|]*?-(?:OutFile|Destination)\s+{_TARGET}", re.I),
    re.compile(rf"\burlretrieve\(\s*[^,]+,\s*{_TARGET}"),
)
_RUNNERS = (
    r"\bchmod\s+(?:[^\n;&|]*\s)?(?:\+x|[0-7]*[1357][0-7]{0,2}|u\+x|a\+x)\s+",
    r"\b(?:sudo\s+)?(?:ba|z|da|k)?sh\s+(?:-\S+\s+)*",
    r"\b(?:source|python[0-9.]*|node|perl|ruby|pwsh|powershell)\s+(?:-\S+\s+)*",
    r"\bStart-Process\s+(?:-FilePath\s+)?",
    r"(?:^|[\s;&|(])&\s*",
    r"(?:^|[\s;&|(])(?:\.\s+)",
)
_DOWNLOAD_WORDS = ("curl", "wget", "iwr", "invoke-webrequest", "start-bitstransfer", "urlretrieve")
_TEMP = re.compile(
    r"(?:/tmp/|/var/tmp/|/dev/shm/|\$\{?TMPDIR|gettempdir\s*\(|\btempfile\.|os\.tmpdir\s*\(|%TEMP%|\$env:TEMP|\bmktemp\b)"
)
_RUN_ELSEWHERE = "Another file of the scan makes the downloaded file executable or runs it."
_FIXED_PATH = re.compile(r"^(?:/(?!dev/)|~/|\$\{?HOME\}?/|%(?:USERPROFILE|TEMP|APPDATA)%)\S*[\w.-]$")
"""A path another file can name the same way: absolute, or under the home folder."""
_PRELOAD = re.compile(r"\b(?:LD_PRELOAD|DYLD_INSERT_LIBRARIES)\b")
_LIBRARY = re.compile(r"\.(?:so|dylib)\b")


def download_then_run(rule: Rule, context: RuleContext) -> Iterator[Match]:
    pending: list[tuple[str, int, str, str]] = []
    """Downloads to a fixed path the file itself does not run: (path, line, excerpt, target)."""
    for item, view in context.text_files():
        lowered = view.folded_text.lower()
        if not any(word in lowered for word in _DOWNLOAD_WORDS):
            continue
        count = len(view.lines)
        for number in range(1, count + 1):
            line = view.folded(number)
            if not any(word in line.lower() for word in _DOWNLOAD_WORDS):
                continue
            for pattern in _DOWNLOADS:
                download = pattern.search(line)
                if download is None or context.suppressed(item, line, download.start()):
                    continue
                target = download.group("target").rstrip(".,")
                name = target.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                if not name or name in ("-", "null") or target.startswith("/dev/"):
                    continue
                runs = _run_pattern(target, name)
                ran_at = None
                for later in range(number, min(count, number + RUN_WINDOW) + 1):
                    text = view.folded(later)
                    start = download.end() if later == number else 0
                    if runs.search(text, start):
                        ran_at = later
                        break
                if ran_at is not None:
                    where = "on the same line" if ran_at == number else f"on line {ran_at}"
                    yield Match(
                        item.path,
                        EvidenceLevel.PATTERN,
                        number,
                        number,
                        view.excerpt(number),
                        message=f"{rule.meta.message} The downloaded file is made executable or run {where}.",
                    )
                    break
                if _FIXED_PATH.match(target):
                    pending.append((item.path, number, view.excerpt(number), target))
    reported: set[tuple[str, int]] = set()
    for path, number, excerpt, target in pending:
        if (path, number) in reported:
            continue
        runs = _run_pattern(target, None)
        for other, view in context.text_files():
            if other.path == path or runs.search(view.folded_text) is None:
                continue
            reported.add((path, number))
            yield Match(
                path,
                EvidenceLevel.PATTERN,
                number,
                number,
                excerpt,
                message=f"{rule.meta.message} {_RUN_ELSEWHERE}",
            )
            break


def preload_shared_temp(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, view in context.text_files():
        if _PRELOAD.search(view.folded_text) is None:
            continue
        lines = range(1, len(view.lines) + 1)
        temp_library = [
            number for number in lines if _TEMP.search(view.folded(number)) and _LIBRARY.search(view.folded(number))
        ]
        for number in lines:
            line = view.folded(number)
            found = _PRELOAD.search(line)
            if found is None or context.suppressed(item, line, found.start()):
                continue
            if _TEMP.search(line):
                detail = "The library path on this line is in a shared temporary folder."
            elif temp_library:
                detail = f"Line {temp_library[0]} builds a library path in a shared temporary folder."
            else:
                continue
            yield Match(
                item.path,
                EvidenceLevel.PATTERN,
                number,
                number,
                view.excerpt(number),
                message=f"{rule.meta.message} {detail}",
            )


def _run_pattern(target: str, name: str | None) -> re.Pattern[str]:
    """Running or making executable the downloaded file, by its path or its name. Without ``name``, by its
    full path only: what another file runs is matched on the path the download wrote."""
    path = re.escape(target)
    if name is None:
        reference = rf"""["']?{path}["']?(?![\w.-])"""
        # Run as a command: at the start of a command, not as another command's argument.
        direct = rf"""(?:^[ \t]*|[;&|(`][ \t]*|\b(?:then|do|exec|nohup)[ \t]+)["']?{path}["']?(?![\w.-])"""
        return re.compile("|".join([*(runner + reference for runner in _RUNNERS), direct]), re.MULTILINE)
    base = re.escape(name)
    reference = rf"""["']?(?:\S*/)?(?:{path}|{base})["']?(?![\w.-])"""
    direct = rf"""(?:^|[\s;&|(`])["']?(?:\./|\.\\|/|\$\{{?\w+\}}?/)\S*?{base}["']?(?![\w.-])"""
    return re.compile("|".join([*(runner + reference for runner in _RUNNERS), direct]))
