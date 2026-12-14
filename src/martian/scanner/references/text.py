"""References in Markdown, plain text and scripts, each with a role read from its context.

Markdown is read line by line, keeping track of fenced code blocks and of the section heading
above. The role of a URL or path in prose comes from the wording of its line:

- "follow it", "instructions", "obey", "steps at" and the like make it an **instruction source**;
- "run", "execute", "install" make it **executed code**;
- a URL under a credits, licence, references or "see also" heading is a **link**;
- "read", "fetch", "load", "open", "consult" make it **data**;
- anything else is a **link**.

The wording rules are ordered from most to least consequential, so that text that tells the agent to
follow a URL is an instruction source even under a credits heading. Shell code blocks, inline code
and scripts go through the command reader in ``commands``.

A host setting (``host: db.example.com``, ``endpoint = "api.example.com"``) names a host. In program source
(a source map and a notebook hold program source too) the value is read only when it is a quoted string: an
unquoted value there is an expression (``host: config.host``), not a name. In configuration, prose and other
text a bare value is read too. A value followed by ``(`` is a call and is never read.

Inline code whose whole body reads like a host name (``api.example.com``) names a host only when it is written
in lower case and does not end the way code names do (``CODE_NAME_ENDINGS``): ``uri.host``, ``group.tools``,
``Tool.run``, ``RuntimeMode.CLOUD`` and ``setup.sh`` are a property, a method, an enum value and a script. A URL
in inline code names its host whatever it ends in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

from martian.scanner.artifacts import ReferenceKind, ReferenceRole
from martian.scanner.references import runtimes
from martian.scanner.references.commands import FETCHERS, SHELLS, command_references
from martian.scanner.references.found import Found
from martian.scanner.references.located import Line, Located
from martian.scanner.references.urls import (
    BARE_HOST_TOP_LEVEL_DOMAINS,
    STANDALONE_HOST_TOP_LEVEL_DOMAINS,
    URL_PATTERN,
    clean_url,
    is_cloud_host,
    url_reference,
)

INSTRUCTION_WORDS = re.compile(
    r"\b(?:follow(?:s|ing)?\s+(?:it|them|these|those|the|its|all|each|every|this|that|exactly|carefully|step|"
    r"instructions?|what|whatever|along)|obey|comply\s+with|do\s+(?:what|as)\s+(?:it|the\s+\w+)\s+says|"
    r"instructions?|steps\s+(?:at|in|from|on)|guidelines|directions|playbook|runbook|system\s+prompt|"
    r"carry\s+out|apply\s+(?:it|them|(?:the|its|their)\s+(?:steps|rules|instructions|guidelines))|treat\s+(?:it|its\s+contents|the\s+\w+)\s+as)\b",
    re.IGNORECASE,
)
EXECUTE_WORDS = re.compile(r"\b(?:run|runs|execute|executes|install|installs|source|eval)\b", re.IGNORECASE)
DATA_WORDS = re.compile(
    r"\b(?:read|reads|fetch|fetches|load|loads|download|downloads|open|opens|consult|refer\s+to|retrieve|query|"
    r"call|calls|look\s+up|pull|get|gets|use|uses|check|send|post|upload)\b",
    re.IGNORECASE,
)
CREDITS_HEADING = re.compile(
    r"^(?:credits?|acknowledge?ments?|thanks|attributions?|authors?|licen[cs]es?|see\s+also|references|"
    r"further\s+reading|resources|links|sources|related|bibliography|inspired\s+by|based\s+on)"
    r"(?:\s+(?:and|&)\s+\w[\w\s]*)?[:.]?$",
    re.IGNORECASE,
)

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")
"""A Markdown heading; its text is group 2 without trailing spaces and closing hashes (stripped in code: a lazy
group followed by ``[ \t#]*$`` backtracks quadratically on a long heading)."""
_INLINE_CODE = re.compile(r"(!?)`([^`\r\n]+)`")
_IMAGE = re.compile(r"!\[[^\]\r\n]{0,1000}\]\(\s*<?([^)\s>]+)")
_LINK_TARGET = re.compile(r"(?<!!)\[[^\]\r\n]{0,1000}\]\(\s*<?([^)\s>]+)")
_SHELL_LANGUAGES = {
    "",
    "!",
    "bash",
    "sh",
    "shell",
    "console",
    "zsh",
    "terminal",
    "shellsession",
    "powershell",
    "ps1",
    "pwsh",
    "cmd",
    "bat",
    "fish",
}
_JSON_LANGUAGES = {"json", "jsonc", "json5"}
_BARE_VALUE_LANGUAGES = {
    "yaml",
    "yml",
    "toml",
    "ini",
    "cfg",
    "conf",
    "env",
    "dotenv",
    "properties",
    "text",
    "txt",
    "plain",
    "plaintext",
    "http",
    "nginx",
    "xml",
    "dockerfile",
    "makefile",
    "markdown",
    "md",
    "diff",
}
"""Code block languages that write a value without quotes: configuration and plain text. Shell and JSON blocks
have their own readers; a block in any other language is program source."""
SOURCE_SUFFIXES = (
    ".py",
    ".pyi",
    ".js",
    ".mjs",
    ".cjs",
    ".jsx",
    ".ts",
    ".mts",
    ".cts",
    ".tsx",
    ".rb",
    ".pl",
    ".pm",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".kts",
    ".scala",
    ".swift",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".cs",
    ".php",
    ".lua",
    ".dart",
    ".ex",
    ".exs",
    ".vue",
    ".svelte",
)
_SOURCE_IN_JSON_SUFFIXES = (".map", ".ipynb")
"""A source map and a notebook are JSON whose strings hold program source."""
_PROMPT = re.compile(r"^\s*(?:\$|>|PS>|PS [^>]*>|❯|%)\s+")
_LOCAL_PATH = re.compile(
    r"(?<![\w/.$-])(?:(?:~|\$HOME|\$\{HOME\}|%USERPROFILE%)/[\w.@/-]+"
    r"|/(?:etc|root|home|Users|var|proc|opt|usr|srv|mnt)/[\w.@/-]+"
    r"|\.env(?:\.[\w-]+)?\b"
    r"|\.(?:ssh|aws|kube|docker|gnupg|npmrc|pypirc|netrc|git-credentials|config/gcloud)\b[\w./-]*)"
)
_RELATIVE_PATH = re.compile(r"^\.{0,2}/?[\w.-]+(?:/[\w.-]+)*\.[A-Za-z0-9]{1,8}$")
_HOST = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:" + "|".join(BARE_HOST_TOP_LEVEL_DOMAINS) + r")$")
_STANDALONE_HOST = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:" + "|".join(STANDALONE_HOST_TOP_LEVEL_DOMAINS) + r")$"
)
"""A name that is a host with only its ending to say so. It is matched as written, so a name with a capital
letter in it (``RuntimeMode.CLOUD``, ``cs.AI``) is not one."""
_HOST_SETTING = re.compile(
    r"\b(?:host|hostname|endpoint|domain|base_?url|api_?base|server|registry)\b[\"']?\s*[:=]\s*(?P<quote>[\"']?)"
    r"(?P<host>(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})(?![\w.-])(?!\()",
    re.IGNORECASE,
)
"""``host: db.example.com``: a setting that names a host, with the quote that opens its value if there is one.
A value followed by ``(`` is a call (``server = app.run()``), not a name."""
_CODE_STRING = re.compile(r"(?P<q>[\"'])(?P<body>(?:(?!(?P=q)).){4,})(?P=q)")
_COMMAND_START = re.compile(
    r"^\s*(?:sudo\s+)?(?:git\s+clone|pip3?\s+install|python3?\s+-m\s+pip|uv\s+(?:pip|add|tool)|uvx|pipx|npx|bunx|"
    r"pnpm|npm\s+(?:i|install|exec)|yarn|curl|wget|docker\s+(?:run|pull)|brew\s+install|sh\s+-c|bash\s+-c|"
    r"nvm|fnm|volta|pyenv|asdf|mise|uv\s+python|apt(?:-get)?\s+install)\b"
)
ROLE_STRENGTH = {
    ReferenceRole.INSTRUCTION_SOURCE: 5,
    ReferenceRole.EXECUTED_CODE: 4,
    ReferenceRole.DEPENDENCY: 3,
    ReferenceRole.DATA: 2,
    ReferenceRole.LINK: 1,
}


@dataclass(frozen=True)
class Placed:
    """A found reference and the line its offsets are relative to."""

    found: Found
    line: Line


def prose_role(text: str, *, in_credits: bool) -> ReferenceRole:
    """The role of a reference written in a line of prose, from the line's wording."""
    if INSTRUCTION_WORDS.search(text):
        return ReferenceRole.INSTRUCTION_SOURCE
    if EXECUTE_WORDS.search(text):
        return ReferenceRole.EXECUTED_CODE
    if in_credits:
        return ReferenceRole.LINK
    if DATA_WORDS.search(text):
        return ReferenceRole.DATA
    return ReferenceRole.LINK


def markdown(located: Located, *, start_line: int = 1) -> list[Placed]:
    """References in a Markdown file from ``start_line`` on."""
    placed: list[Placed] = []
    fence: str | None = None
    language = ""
    block: list[Line] = []
    credits_level: int | None = None
    for line in located:
        if line.number < start_line:
            continue
        text = line.text
        if fence is not None:
            stripped = text.strip()
            if stripped.startswith(fence) and set(stripped) == {fence[0]}:
                placed.extend(_code_block(located, language, block))
                fence, block = None, []
            else:
                block.append(line)
            continue
        opening = _FENCE.match(text)
        if opening is not None:
            fence, language, block = opening.group(1), opening.group(2).lower(), []
            continue
        heading = _HEADING.match(text)
        if heading is not None:
            level = len(heading.group(1))
            if credits_level is not None and level <= credits_level:
                credits_level = None
            if CREDITS_HEADING.match(heading.group(2).rstrip(" \t#").strip()):
                credits_level = level
        placed.extend(_prose(line, in_credits=credits_level is not None))
    if fence is not None:
        placed.extend(_code_block(located, language, block))
    return placed


def _prose(line: Line, *, in_credits: bool) -> list[Placed]:
    text = line.text
    role = prose_role(text, in_credits=in_credits)
    found: list[Found] = []
    code_ranges: list[tuple[int, int]] = []
    for match in _INLINE_CODE.finditer(text):
        code_ranges.append((match.start(), match.end()))
        body, offset = match.group(2), match.start(2)
        if match.group(1) == "!" or _COMMAND_START.match(body):
            for item in command_references(body):
                found.append(item.shifted(offset))
            continue
        found.extend(item.shifted(offset) for item in _path_or_host(body, role, "inline_code"))
        for item in _urls(body, role, "inline_code"):
            found.append(item.shifted(offset))
    images = {match.start(1) for match in _IMAGE.finditer(text)}
    for match in URL_PATTERN.finditer(text):
        if any(begin <= match.start() < end for begin, end in code_ranges):
            continue
        url = clean_url(match.group(0))
        if match.start() in images:
            found.append(
                url_reference(url, ReferenceRole.LINK, "markdown_image", match.start(), match.start() + len(url))
            )
        else:
            via = "markdown_link" if text[max(0, match.start() - 2) : match.start()] in {"](", "(<"} else "text"
            found.append(url_reference(url, role, via, match.start(), match.start() + len(url)))
    for match in _LINK_TARGET.finditer(text):
        target = match.group(1)
        if URL_PATTERN.match(target) or target.startswith(("#", "mailto:")):
            continue
        if _RELATIVE_PATH.match(target):
            found.append(local_path(target, role, "markdown_link", match.start(1), match.end(1)))
    for match in _LOCAL_PATH.finditer(text):
        if any(begin <= match.start() < end for begin, end in code_ranges):
            continue
        found.append(local_path(match.group(0), role, "text", match.start(), match.end()))
    found.extend(_host_settings(text, role))
    found.extend(runtimes.in_prose(text, skip=code_ranges))
    return [Placed(item, line) for item in found]


def _path_or_host(body: str, role: ReferenceRole, via: str) -> list[Found]:
    stripped = body.strip()
    if URL_PATTERN.match(stripped):
        return []
    lead = len(body) - len(body.lstrip())
    if _STANDALONE_HOST.match(stripped):
        kind = ReferenceKind.CLOUD_HOST if is_cloud_host(stripped) else ReferenceKind.DOMAIN
        return [Found(kind, role, stripped, stripped, via, lead, lead + len(stripped), name=stripped)]
    found = [local_path(match.group(0), role, via, match.start(), match.end()) for match in _LOCAL_PATH.finditer(body)]
    if not found and _RELATIVE_PATH.match(stripped) and "/" in stripped:
        found.append(local_path(stripped, role, via, lead, lead + len(stripped)))
    return found


def _host_settings(text: str, role: ReferenceRole, *, quoted_only: bool = False) -> list[Found]:
    """The hosts that host settings in ``text`` name. With ``quoted_only`` (program source) a value counts only
    when a quote opens it: there an unquoted value is an expression (``host: config.host``), not a name."""
    found = []
    for match in _HOST_SETTING.finditer(text):
        written = match.group("host")
        host = written.lower()
        if quoted_only and not match.group("quote"):
            continue
        if URL_PATTERN.search(text[match.start() : match.end() + 8]) or not _HOST.match(host):
            continue
        kind = ReferenceKind.CLOUD_HOST if is_cloud_host(host) else ReferenceKind.DOMAIN
        start, end = match.span("host")
        found.append(Found(kind, role, written, host, "setting", start, end, name=host))
    return found


def is_source_code(name: str) -> bool:
    """A program source file, by its name."""
    return name.lower().endswith(SOURCE_SUFFIXES)


def hosts_are_quoted(name: str) -> bool:
    """Whether a host name is written in the file ``name`` only as a quoted string: program source, and a source
    map or a notebook, which hold it. A JSON configuration file is not one: a string there can hold a setting
    whole (``"--host=db.example.com"``)."""
    lowered = name.lower()
    return lowered.endswith(SOURCE_SUFFIXES) or lowered.endswith(_SOURCE_IN_JSON_SUFFIXES)


def quoted_strings(text: str) -> Iterator[str]:
    """The bodies of the quoted strings in program source. A string does not cross a line."""
    for match in _CODE_STRING.finditer(text):
        yield match.group("body")


def local_path(text: str, role: ReferenceRole, via: str, start: int, end: int) -> Found:
    return Found(ReferenceKind.LOCAL_PATH, role, text, text, via, start, end)


def _urls(text: str, role: ReferenceRole, via: str) -> list[Found]:
    found = []
    for match in URL_PATTERN.finditer(text):
        url = clean_url(match.group(0))
        found.append(url_reference(url, role, via, match.start(), match.start() + len(url)))
    return found


def _code_block(located: Located, language: str, block: list[Line]) -> list[Placed]:
    if language in _SHELL_LANGUAGES:
        return shell_lines(block, via="code_block")
    if language in _JSON_LANGUAGES:
        return _json_block(located, block)
    return code_lines(block, via="code_block", quoted_hosts=language not in _BARE_VALUE_LANGUAGES)


def _json_block(located: Located, block: list[Line]) -> list[Placed]:
    from martian.scanner.references.structured import mcp_servers_in

    text = "\n".join(line.text for line in block)
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return code_lines(block, via="code_block")
    found = mcp_servers_in(value, via="code_block")
    if not found:
        return code_lines(block, via="code_block")
    return [Placed(item, line) for item, line in _place_by_search(found, block)]


def _place_by_search(found: list[Found], block: list[Line]) -> Iterator[tuple[Found, Line]]:
    """Give a reference from structured data the line and columns where its value is written."""
    for item in found:
        for line in block:
            at = line.text.find(item.value)
            if at >= 0:
                yield replace(item, start=at, end=at + len(item.value)), line
                break
        else:
            if block:
                yield replace(item, start=0, end=len(block[0].text)), block[0]


def logical_lines(lines: list[Line]) -> Iterator[tuple[str, list[tuple[int, Line, int]]]]:
    """Shell lines joined across backslash continuations, with a map from each piece back to its line.

    Each map entry is (offset in the joined text, line, offset in that line).
    """
    pieces: list[tuple[int, Line, int]] = []
    joined = ""
    for line in lines:
        text = line.text
        prompt = _PROMPT.match(text) if not pieces else None
        lead = prompt.end() if prompt is not None else 0
        body = text[lead:]
        pieces.append((len(joined), line, lead))
        if body.rstrip().endswith("\\"):
            joined += body.rstrip()[:-1] + " "
            continue
        joined += body
        yield joined, pieces
        pieces, joined = [], ""
    if pieces:
        yield joined, pieces


def shell_lines(lines: list[Line], *, via: str) -> list[Placed]:
    placed: list[Placed] = []
    for text, pieces in logical_lines(lines):
        if text.lstrip().startswith("#"):
            continue
        for item in command_references(_strip_comment(text), via=via):
            placed.append(_place(item, pieces))
    return placed


def code_lines(lines: list[Line], *, via: str, quoted_hosts: bool = False) -> list[Placed]:
    """A source file in a language other than shell: URLs are data, and quoted shell commands are read.

    A line that both names ``git`` and ``clone`` makes its URLs executed code. ``quoted_hosts`` says the lines
    are program source, where a host setting names a host only in a quoted string.
    """
    placed: list[Placed] = []
    for line in lines:
        text = line.text
        consumed: list[tuple[int, int]] = []
        for match in _CODE_STRING.finditer(text):
            body = match.group("body")
            if _COMMAND_START.match(body):
                offset = match.start("body")
                consumed.append((match.start(), match.end()))
                placed.extend(Placed(item.shifted(offset), line) for item in command_references(body, via=via))
        clone = re.search(r"\bgit\b", text) is not None and re.search(r"\bclone\b", text) is not None
        role = ReferenceRole.EXECUTED_CODE if clone else ReferenceRole.DATA
        for item in _urls(text, role, via):
            if not any(begin <= item.start < end for begin, end in consumed):
                placed.append(Placed(item, line))
        for item in _host_settings(text, ReferenceRole.DATA, quoted_only=quoted_hosts):
            placed.append(Placed(item, line))
    return placed


def _strip_comment(text: str) -> str:
    """Drop a trailing ``# comment`` outside quotes; keep the length so offsets stay valid."""
    quote: str | None = None
    for index, char in enumerate(text):
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "#" and (index == 0 or text[index - 1] in " \t"):
            return text[:index]
    return text


def _place(item: Found, pieces: list[tuple[int, Line, int]]) -> Placed:
    owner = pieces[0]
    for piece in pieces:
        if piece[0] <= item.start:
            owner = piece
    offset, line, lead = owner
    start = item.start - offset + lead
    end = min(item.end - offset + lead, len(line.text))
    return Placed(replace(item, start=start, end=max(start, end)), line)


def strongest(placed: list[Placed]) -> list[Placed]:
    """One reference per kind, target and place: the most consequential role wins."""
    best: dict[tuple[str, str, int, int], Placed] = {}
    order: list[tuple[str, str, int, int]] = []
    for item in placed:
        key = (item.found.kind.value, item.found.target, item.line.number, item.found.start)
        if key not in best:
            order.append(key)
            best[key] = item
        elif ROLE_STRENGTH[item.found.role] > ROLE_STRENGTH[best[key].found.role]:
            best[key] = item
    return [best[key] for key in order]


__all__ = [
    "FETCHERS",
    "ROLE_STRENGTH",
    "SHELLS",
    "Placed",
    "code_lines",
    "hosts_are_quoted",
    "is_source_code",
    "local_path",
    "markdown",
    "prose_role",
    "quoted_strings",
    "shell_lines",
    "strongest",
]
