"""Shell data flow, line by line, with continuation lines joined.

Variables are followed through assignments (``NAME=$(...)``, ``NAME="..."``, ``read NAME <``,
``export NAME=...``). A command reads a credential file when a reader (``cat``, ``base64``, ``<``,
``$(<...)``, ``tar``, ``cp`` and similar) is given its path; it reads the whole environment with
``env``, ``printenv``, ``export -p``, ``declare -x`` or ``set`` alone. Network sends are ``curl``
and ``wget`` with data, form, upload or header options, ``nc``, ``ncat`` and ``socat``, and
``/dev/tcp``. A pipeline joins its parts: ``env | base64 | curl -d @- ...`` sends the environment.
"""

from __future__ import annotations

import re

from martian.scanner.codeflow import CREDENTIAL_PATH, Analysis, Flow, SinkKind, Site, SourceKind

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+|local\s+|readonly\s+|declare\s+(?:-\w+\s+)*)?([A-Za-z_]\w*)=(.*)$")
_READ_INTO = re.compile(r"\bread\s+(?:-\w+\s+)*([A-Za-z_]\w*)\s*<\s*(\S+)")
_VARIABLE = re.compile(r"\$\{?([A-Za-z_]\w*)")
_READERS = frozenset(
    {"cat", "base64", "xxd", "od", "head", "tail", "tac", "less", "more", "gzip", "bzip2", "xz", "zip", "tar", "cp",
     "scp", "rsync", "openssl", "gpg", "jq", "strings", "sed", "awk", "grep", "dd", "tee"}
)  # fmt: skip
_STAGE_BREAK = re.compile(r"\||\$\(|`|\(")
_REDIRECT_IN = re.compile(r"(?:\$\(\s*<|<)\s*[\"']?(?P<path>[^\s|;&<>()\"']+)")
_WHOLE_ENVIRONMENT = re.compile(
    r"(?:^|[|;&(`]\s*|\$\(\s*)(?:env|printenv|export\s+-p|declare\s+-x|set)\s*(?:$|[|>);`])"
)
_DOWNLOAD = re.compile(r"(?:^|[|;&(`]\s*|\$\(\s*)(?:curl|wget)\b(?![^|;&]*\s(?:-o|-O|--output|--output-document)\s)")
_SEND = re.compile(
    r"\b(?:curl\b[^|;&]*?\s(?:-d|--data(?:-\w+)?|-F|--form(?:-string)?|-T|--upload-file|-H|--header|--json)\b"
    r"|wget\b[^|;&]*?--(?:post-data|post-file|body-data|body-file|header)\b"
    r"|(?:nc|ncat|netcat|socat)\s|/dev/(?:tcp|udp)/)"
)
_URL_VARIABLE = re.compile(r"\b(?:curl|wget)\b[^|;&]*?https?://\S*\$\{?([A-Za-z_]\w*)")
_EXECUTE = re.compile(
    r"(?:^|[|;&(`]\s*)(?:eval\s|(?:ba|z|k|da)?sh\s+-c\s|source\s+<\(|\.\s+<\(|python[0-9.]*\s+-c\s|node\s+-e\s)"
)


def analyse_shell(text: str) -> Analysis:
    lines = _logical_lines(text)
    names: dict[str, Site] = {}
    reads: dict[tuple[int, SourceKind], Site] = {}

    def read(line: int, kind: SourceKind) -> Site:
        return reads.setdefault((line, kind), Site(line, kind))

    def sources(number: int, command: str) -> Site | None:
        if _reads_credential(command):
            return read(number, SourceKind.CREDENTIAL_FILE)
        for found in _REDIRECT_IN.finditer(command):
            if CREDENTIAL_PATH.search(_unquoted(found.group("path"))):
                return read(number, SourceKind.CREDENTIAL_FILE)
        if _WHOLE_ENVIRONMENT.search(command):
            return read(number, SourceKind.ENVIRONMENT)
        if _DOWNLOAD.search(command) and not _SEND.search(command):
            return read(number, SourceKind.DOWNLOAD)
        for name in _VARIABLE.findall(command):
            if name in names:
                return names[name]
        return None

    for _ in range(4):
        before = len(names)
        for number, _, line in lines:
            for command in _commands(line):
                assigned = _ASSIGNMENT.match(command)
                if assigned is not None:
                    site = sources(number, assigned.group(2))
                    if site is not None:
                        names.setdefault(assigned.group(1), site)
                into = _READ_INTO.search(command)
                if into is not None and CREDENTIAL_PATH.search(_unquoted(into.group(2))):
                    names.setdefault(into.group(1), read(number, SourceKind.CREDENTIAL_FILE))
        if len(names) == before:
            break

    flows: dict[tuple[int, int, SinkKind], Flow] = {}
    for number, last, line in lines:
        for command in _commands(line):
            if _ASSIGNMENT.match(command) and not _SEND.search(command) and not _EXECUTE.search(command):
                continue
            stages = command.split("|")
            for index, stage in enumerate(stages):
                sink = (
                    SinkKind.NETWORK
                    if _SEND.search(stage) or _URL_VARIABLE.search(stage)
                    else SinkKind.EXECUTION
                    if _EXECUTE.search(stage) or re.match(r"\s*(?:ba|z|k|da)?sh\s*$", stage)
                    else None
                )
                if sink is None:
                    continue
                upstream = "|".join(stages[:index])
                site = (sources(number, upstream) if upstream else None) or _in_stage(stage, names, number)
                if site is None:
                    continue
                wanted = SinkKind.EXECUTION if site.kind is SourceKind.DOWNLOAD else SinkKind.NETWORK
                # Downloading and running on one line is the commands pack's CMD-PIPE-TO-SHELL and
                # CMD-DOWNLOAD-THEN-RUN; this analysis adds the flows that cross lines.
                if sink is wanted and not (sink is SinkKind.EXECUTION and site.line == number):
                    flows.setdefault((site.line, number, sink), Flow(site, number, sink, last))
    return Analysis("shell", tuple(sorted(reads.values(), key=lambda item: item.line)), tuple(flows.values()))


def _reads_credential(command: str) -> bool:
    """Whether a reader command in ``command`` (or in one of its pipeline stages) is given a credential path."""
    for stage in _STAGE_BREAK.split(command):
        words = stage.split()
        while words and (words[0] == "sudo" or "=" in words[0]):
            words = words[1:]
        if words and words[0] in _READERS and any(CREDENTIAL_PATH.search(_unquoted(word)) for word in words[1:]):
            return True
    return False


def _in_stage(stage: str, names: dict[str, Site], number: int) -> Site | None:
    for name in _VARIABLE.findall(stage):
        if name in names:
            return names[name]
    for found in re.finditer(r"(?:@|--upload-file\s+|-T\s+|--post-file=?)\s*[\"']?([^\s\"']+)", stage):
        if CREDENTIAL_PATH.search(_unquoted(found.group(1))):
            return Site(number, SourceKind.CREDENTIAL_FILE)
    for found in _REDIRECT_IN.finditer(stage):
        if CREDENTIAL_PATH.search(_unquoted(found.group("path"))):
            return Site(number, SourceKind.CREDENTIAL_FILE)
    return None


def _logical_lines(text: str) -> list[tuple[int, int, str]]:
    """Lines with backslash continuations joined, with their first and last line; comments removed."""
    joined: list[tuple[int, int, str]] = []
    pending: list[str] = []
    start = 1
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.rstrip("\r")
        if not pending:
            start = number
        if line.rstrip().endswith("\\"):
            pending.append(line.rstrip()[:-1])
            continue
        pending.append(line)
        logical = " ".join(pending)
        pending = []
        stripped = logical.lstrip()
        if stripped.startswith("#"):
            continue
        joined.append((start, number, re.sub(r"\s#\s.*$", "", logical)))
    if pending:
        joined.append((start, start + len(pending) - 1, " ".join(pending)))
    return joined


def _commands(line: str) -> list[str]:
    """A line split into commands at ``;``, ``&&`` and ``||`` outside quotes; pipes stay inside a command."""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    depth = 0
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == quote:
                quote = None
            current.append(char)
        elif char in "'\"":
            quote = char
            current.append(char)
        elif char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth = max(0, depth - 1)
            current.append(char)
        elif depth == 0 and (char == ";" or line.startswith("&&", index) or line.startswith("||", index)):
            parts.append("".join(current))
            current = []
            index += 2 if char in "&|" else 1
            continue
        else:
            current.append(char)
        index += 1
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _unquoted(path: str) -> str:
    return path.strip("\"'").replace("${HOME}", "~").replace("$HOME", "~")
