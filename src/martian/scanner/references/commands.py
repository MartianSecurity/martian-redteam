"""References in a shell command line: what it clones, installs, launches, downloads and runs.

The command is tokenised, never run. A small tokenizer keeps each token's position so a reference
can cite the exact characters. Quotes are honoured; an unbalanced quote runs to the end of the line.

Roles: a clone, a launched package (``npx``, ``uvx``) and a download piped into a shell are
executed code; an installed package is a dependency; any other download is data.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from martian.scanner.artifacts import PinState, ReferenceKind, ReferenceRole
from martian.scanner.references import runtimes
from martian.scanner.references.found import Found, package, repository
from martian.scanner.references.specs import (
    PackageSpec,
    git_repository,
    github_repository,
    npm_pin,
    parse_npm_spec,
    parse_pypi_requirement,
)
from martian.scanner.references.urls import URL_PATTERN, clean_url, url_reference

_OPERATORS = ("&&", "||", "<(", "$(", "|", ";", "&", "(", ")", "`", "\n")
_WRAPPERS = {"sudo", "env", "exec", "time", "nohup", "command", "nice", "xargs"}
SHELLS = {
    "sh",
    "bash",
    "zsh",
    "dash",
    "ksh",
    "fish",
    "python",
    "python3",
    "node",
    "perl",
    "ruby",
    "source",
    ".",
    "eval",
    "iex",
    "invoke-expression",
    "pwsh",
    "powershell",
}
FETCHERS = {"curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod", "http", "https"}
_PIP_VALUE_FLAGS = {
    "-r",
    "--requirement",
    "-c",
    "--constraint",
    "-e",
    "--editable",
    "-i",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "-t",
    "--target",
    "--python",
    "-p",
    "--prefix",
    "--root",
    "--platform",
    "--python-version",
    "--implementation",
    "--abi",
    "--src",
    "--upgrade-strategy",
    "--index",
    "--default-index",
    "--group",
    "--extra",
    "--optional",
    "--dev-group",
    "--spec",
}
_NPM_VALUE_FLAGS = {"--registry", "--prefix", "-C", "--cache", "--tag", "--workspace", "-w", "--filter", "--dir"}
_NPX_VALUE_FLAGS = {"--registry", "--cache", "-c", "--call", "--node-options", "--userconfig"}
_DOCKER_VALUE_FLAGS = {
    "-e",
    "--env",
    "--env-file",
    "-v",
    "--volume",
    "-p",
    "--publish",
    "--name",
    "--network",
    "--net",
    "-w",
    "--workdir",
    "--entrypoint",
    "-u",
    "--user",
    "--mount",
    "-l",
    "--label",
    "--platform",
    "-h",
    "--hostname",
    "--add-host",
    "--cpus",
    "-m",
    "--memory",
    "--restart",
    "--pull",
    "--cap-add",
    "--cap-drop",
    "--security-opt",
    "--tmpfs",
    "--device",
    "--log-driver",
    "--runtime",
    "--ulimit",
    "--gpus",
    "--ipc",
    "--pid",
    "--shm-size",
    "--stop-signal",
}
_GIT_VALUE_FLAGS = {
    "-b",
    "--branch",
    "--depth",
    "-c",
    "--config",
    "-o",
    "--origin",
    "--reference",
    "--separate-git-dir",
    "-j",
    "--jobs",
    "--filter",
    "--shallow-since",
    "--shallow-exclude",
    "--template",
    "-u",
    "--upload-pack",
}
_INSTALL_VERBS = {"install", "i", "add", "ci"}


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    operator: bool = False
    quoted: bool = False


def tokenize(text: str) -> list[Token]:
    """Words and operators with their positions. Quotes are removed from a word's text."""
    tokens: list[Token] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \t\r":
            index += 1
            continue
        operator = next((op for op in _OPERATORS if text.startswith(op, index)), None)
        if operator is not None:
            tokens.append(Token(operator, index, index + len(operator), operator=True))
            index += len(operator)
            continue
        start = index
        word: list[str] = []
        quoted = False
        while index < length:
            char = text[index]
            if char in " \t\r" or any(text.startswith(op, index) for op in _OPERATORS):
                break
            if char in "'\"":
                quoted = True
                close = text.find(char, index + 1)
                close = length if close < 0 else close
                word.append(text[index + 1 : close])
                index = close + 1
                continue
            if char == "\\" and index + 1 < length:
                word.append(text[index + 1])
                index += 2
                continue
            word.append(char)
            index += 1
        tokens.append(Token("".join(word), start, min(index, length), quoted=quoted))
    return tokens


def command_references(
    command: str, *, via: str = "shell_command", default_role: ReferenceRole | None = None
) -> list[Found]:
    """Every reference a command line names, with offsets into ``command``.

    ``default_role`` overrides the role of URLs no handler claimed; by default they are data.
    """
    tokens = tokenize(command)
    segments: list[tuple[list[Token], str | None, str | None]] = []
    current: list[Token] = []
    previous_operator: str | None = None
    for token in tokens:
        if token.operator:
            segments.append((current, previous_operator, token.text))
            current = []
            previous_operator = token.text
        else:
            current.append(token)
    segments.append((current, previous_operator, None))

    programs = [_program(words)[0] for words, _before, _after in segments]
    found: list[Found] = []
    for index, (words, before, after) in enumerate(segments):
        program, rest = _program(words)
        if program is None:
            continue
        piped_to_shell = after == "|" and index + 1 < len(programs) and programs[index + 1] in SHELLS
        substituted_into_shell = (
            before in {"<(", "$(", "`"} and index > 0 and any(name in SHELLS for name in programs[:index] if name)
        )
        executed = piped_to_shell or substituted_into_shell
        found.extend(_segment(program, rest, executed, via, default_role))
        if program in SHELLS and program not in {"source", ".", "eval"}:
            found.extend(_shell_dash_c(rest, via, default_role))
    return _unique(found)


def _program(words: list[Token]) -> tuple[str | None, list[Token]]:
    index = 0
    while index < len(words):
        word = words[index].text
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", word) or word in _WRAPPERS or (word.startswith("-") and index > 0):
            index += 1
            continue
        name = posixpath.basename(word).lower()
        return name.removesuffix(".exe"), words[index + 1 :]
    return None, []


def _segment(
    program: str, words: list[Token], executed: bool, via: str, default_role: ReferenceRole | None
) -> list[Found]:
    claimed: set[int] = set()
    found: list[Found] = []

    def add(item: Found | None, token: Token) -> None:
        if item is not None:
            found.append(item)
            claimed.add(token.start)

    if program == "git" and words and words[0].text in {"clone", "submodule", "pull", "fetch"}:
        args = words[1:]
        if words[0].text == "submodule":
            args = args[1:] if args and args[0].text == "add" else []
        branch = _flag_value(args, {"-b", "--branch"})
        positional = _positional(args, _GIT_VALUE_FLAGS)
        if positional:
            token = positional[0]
            add(_repository_or_url(token, ReferenceRole.EXECUTED_CODE, via, branch), token)
    elif program in {"pip", "pip3", "pipx"} or (program in {"python", "python3"} and _is_python_m_pip(words)):
        args = words[2:] if program in {"python", "python3"} else words
        found.extend(_pip(args, via, claimed, launch=program == "pipx" and bool(args) and args[0].text == "run"))
    elif program == "uv" and words:
        verb = words[0].text
        if verb == "pip" and len(words) > 1 and words[1].text == "install":
            found.extend(_pip(words[1:], via, claimed))
        elif verb == "add":
            found.extend(_pip([Token("install", 0, 0), *words[1:]], via, claimed))
        elif verb == "tool" and len(words) > 1 and words[1].text in {"install", "run"}:
            found.extend(_python_launch(words[2:], via, claimed, words[1].text == "run"))
        elif verb == "python":
            found.extend(_version_manager("uv", words, via))
    elif program in {"uvx", "pipx"}:
        found.extend(_python_launch(words, via, claimed, True))
    elif program in {"poetry", "pdm", "rye", "hatch"} and words and words[0].text == "add":
        found.extend(_pip([Token("install", 0, 0), *words[1:]], via, claimed))
    elif program in {"npx", "bunx", "pnpx"}:
        found.extend(_npm_launch(words, via, claimed))
    elif program in {"npm", "pnpm", "yarn", "bun"} and words:
        verb = words[0].text
        if verb in {"exec", "x", "dlx"}:
            found.extend(_npm_launch(words[1:], via, claimed))
        elif verb in _INSTALL_VERBS or (program == "yarn" and verb == "global" and len(words) > 1):
            args = words[2:] if verb == "global" else words[1:]
            for token in _positional(args, _NPM_VALUE_FLAGS):
                add(_npm_package(token, ReferenceRole.DEPENDENCY, via), token)
    elif program in {"docker", "podman", "nerdctl"} and words and words[0].text in {"run", "pull", "create"}:
        role = ReferenceRole.DEPENDENCY if words[0].text == "pull" else ReferenceRole.EXECUTED_CODE
        positional = _positional(words[1:], _DOCKER_VALUE_FLAGS)
        if positional:
            token = positional[0]
            add(image_reference(token.text, role, via, token.start, token.end), token)
    elif program == "brew" and words and words[0].text in {"install", "tap"}:
        for token in _positional(words[1:], set()):
            add(_other_package("homebrew", token, via), token)
            name, _, version = token.text.partition("@")
            if name.lower() in runtimes.ALIASES:
                found.append(
                    runtimes.runtime(
                        name, version or None, ReferenceRole.DEPENDENCY, token.text, via, token.start, token.end
                    )
                )
    elif program in _VERSION_MANAGERS and words:
        found.extend(_version_manager(program, words, via))
    elif program in {"go", "cargo", "gem"} and words and words[0].text in {"install", "get"}:
        ecosystem = {"go": "go", "cargo": "crates.io", "gem": "rubygems"}[program]
        for token in _positional(words[1:], {"--version", "-v", "--git", "--branch", "--tag", "--rev"}):
            add(_other_package(ecosystem, token, via), token)
    elif program == "claude" and len(words) > 1 and words[0].text == "mcp" and words[1].text == "add":
        dash = next((index for index, token in enumerate(words) if token.text == "--"), None)
        if dash is not None:
            inner = words[dash + 1 :]
            inner_program, inner_rest = _program(inner)
            if inner_program is not None:
                found.extend(_segment(inner_program, inner_rest, executed, via, default_role))
                claimed.update(token.start for token in inner)
    elif program in {"plugin", "claude"} and _plugin_command(program, words):
        found.extend(_plugin(words, via, claimed))
    if program in {"npx", "pnpx", "bunx"} and words and _positional(words, _NPX_VALUE_FLAGS)[:1]:
        found.extend(_skills_add(words, via, claimed))

    if program in SHELLS:
        claimed.update(words[index + 1].start for index, token in enumerate(words[:-1]) if token.text == "-c")
    url_role = default_role or ReferenceRole.DATA
    if program in FETCHERS:
        url_role = ReferenceRole.EXECUTED_CODE if executed else ReferenceRole.DATA
    for token in words:
        if token.start in claimed:
            continue
        for match in URL_PATTERN.finditer(token.text):
            url = clean_url(match.group(0))
            found.append(url_reference(url, url_role, via, token.start, token.end))
    return found


def _shell_dash_c(words: list[Token], via: str, default_role: ReferenceRole | None) -> list[Found]:
    """``sh -c "..."``: the string is a command of its own, and what it downloads it runs."""
    for index, token in enumerate(words[:-1]):
        if token.text == "-c":
            inner = words[index + 1]
            offset = inner.start + (1 if inner.quoted else 0)
            nested = command_references(inner.text, via=via, default_role=default_role)
            return [
                item.shifted(offset)
                if item.role is not ReferenceRole.DATA or item.kind is ReferenceKind.PACKAGE
                else _as_executed(item.shifted(offset))
                for item in nested
            ]
    return []


def _as_executed(item: Found) -> Found:
    return replace(item, role=ReferenceRole.EXECUTED_CODE)


def _is_python_m_pip(words: list[Token]) -> bool:
    return len(words) >= 2 and words[0].text == "-m" and words[1].text == "pip"


def _pip(words: list[Token], via: str, claimed: set[int], *, launch: bool = False) -> list[Found]:
    if not words or words[0].text not in {"install", "run", "download"}:
        return []
    found: list[Found] = []
    args = words[1:]
    index = 0
    while index < len(args):
        token = args[index]
        text = token.text
        if text in {"-r", "--requirement", "-c", "--constraint"} and index + 1 < len(args):
            value = args[index + 1]
            found.append(_local_path(value.text, ReferenceRole.DEPENDENCY, via, value.start, value.end))
            claimed.add(value.start)
            index += 2
            continue
        if text in {"-i", "--index-url", "--extra-index-url", "--index", "--default-index", "-f", "--find-links"}:
            if index + 1 < len(args):
                value = args[index + 1]
                if URL_PATTERN.match(value.text):
                    found.append(url_reference(value.text, ReferenceRole.DEPENDENCY, via, value.start, value.end))
                    claimed.add(value.start)
            index += 2
            continue
        if text in {"-e", "--editable"} and index + 1 < len(args):
            index += 1
            token = args[index]
            text = token.text
        elif text.startswith("-"):
            index += 1 + (1 if text in _PIP_VALUE_FLAGS and "=" not in text else 0)
            continue
        item = _python_requirement(token, ReferenceRole.EXECUTED_CODE if launch else ReferenceRole.DEPENDENCY, via)
        if item is not None:
            found.append(item)
            claimed.add(token.start)
        index += 1
        if launch:
            break
    return found


def _python_launch(words: list[Token], via: str, claimed: set[int], run: bool) -> list[Found]:
    """``uvx pkg``, ``uv tool run pkg``, ``pipx run pkg``: the package runs. ``--from`` and ``--with`` name more."""
    found: list[Found] = []
    role = ReferenceRole.EXECUTED_CODE if run else ReferenceRole.DEPENDENCY
    index = 0
    from_given = False
    while index < len(words):
        token = words[index]
        if token.text in {"--from", "--with", "-w", "--spec"} and index + 1 < len(words):
            value = words[index + 1]
            for part in value.text.split(",") if token.text in {"--with", "-w"} else [value.text]:
                item = _python_requirement(Token(part, value.start, value.end), role, via)
                if item is not None:
                    found.append(item)
            claimed.add(value.start)
            from_given = from_given or token.text in {"--from", "--spec"}
            index += 2
            continue
        if token.text.startswith("-"):
            index += 1 + (1 if token.text in _PIP_VALUE_FLAGS and "=" not in token.text else 0)
            continue
        if token.text == "run" and index == 0:
            index += 1
            continue
        if not from_given:
            item = _python_requirement(token, role, via)
            if item is not None:
                found.append(item)
                claimed.add(token.start)
        break
    return found


def _npm_launch(words: list[Token], via: str, claimed: set[int]) -> list[Found]:
    """``npx -y pkg args``: the package runs. ``-p``/``--package`` names it explicitly."""
    found: list[Found] = []
    explicit = False
    index = 0
    while index < len(words):
        token = words[index]
        if token.text in {"-p", "--package"} and index + 1 < len(words):
            value = words[index + 1]
            item = _npm_package(value, ReferenceRole.EXECUTED_CODE, via)
            if item is not None:
                found.append(item)
                claimed.add(value.start)
            explicit = True
            index += 2
            continue
        if token.text.startswith("--package="):
            item = _npm_package(
                Token(token.text.split("=", 1)[1], token.start, token.end), ReferenceRole.EXECUTED_CODE, via
            )
            if item is not None:
                found.append(item)
                claimed.add(token.start)
            explicit = True
            index += 1
            continue
        if token.text.startswith("-"):
            index += 1 + (1 if token.text in _NPX_VALUE_FLAGS else 0)
            continue
        if token.text == "--":
            index += 1
            continue
        if not explicit:
            item = _npm_package(token, ReferenceRole.EXECUTED_CODE, via)
            if item is not None:
                found.append(item)
                claimed.add(token.start)
        break
    return found


def _skills_add(words: list[Token], via: str, claimed: set[int]) -> list[Found]:
    """``npx skills add owner/repo``: the named repository is another add-on that gets installed."""
    positional = _positional(words, _NPX_VALUE_FLAGS)
    if len(positional) < 3 or positional[0].text.split("@", 1)[0] != "skills" or positional[1].text != "add":
        return []
    token = positional[2]
    spec = github_repository(token.text)
    if spec is None:
        return []
    claimed.add(token.start)
    return [repository(spec, ReferenceRole.DEPENDENCY, token.text, via, token.start, token.end)]


def _plugin_command(program: str, words: list[Token]) -> bool:
    texts = [token.text for token in words[:3]]
    if program == "claude":
        if texts[:1] != ["plugin"]:
            return False
        texts = texts[1:]
    return texts[:2] == ["marketplace", "add"] or texts[:1] == ["install"]


def _plugin(words: list[Token], via: str, claimed: set[int]) -> list[Found]:
    """``/plugin marketplace add owner/repo`` and ``/plugin install name@marketplace``."""
    texts = [token.text for token in words]
    if texts[:1] == ["plugin"]:
        words, texts = words[1:], texts[1:]
    found: list[Found] = []
    if texts[:2] == ["marketplace", "add"] and len(words) > 2:
        token = words[2]
        spec = github_repository(token.text)
        if spec is not None:
            found.append(repository(spec, ReferenceRole.DEPENDENCY, token.text, via, token.start, token.end))
        elif URL_PATTERN.match(token.text):
            found.append(url_reference(token.text, ReferenceRole.DEPENDENCY, via, token.start, token.end))
        claimed.add(token.start)
    elif texts[:1] == ["install"] and len(words) > 1:
        token = words[1]
        found.append(
            Found(
                ReferenceKind.ADD_ON,
                ReferenceRole.DEPENDENCY,
                token.text,
                f"plugin:{token.text}",
                via,
                token.start,
                token.end,
                ecosystem="claude-plugin",
                name=token.text,
            )
        )
        claimed.add(token.start)
    return found


def _python_requirement(token: Token, role: ReferenceRole, via: str) -> Found | None:
    text = token.text
    if URL_PATTERN.match(text) or text.startswith("git+"):
        return _repository_or_url(token, role, via, None)
    if text.startswith((".", "/", "~")) or text.endswith((".whl", ".tar.gz", ".zip")):
        return _local_path(text, role, via, token.start, token.end)
    spec = parse_pypi_requirement(text)
    return package(spec, role, text, via, token.start, token.end) if spec is not None else None


def _npm_package(token: Token, role: ReferenceRole, via: str) -> Found | None:
    text = token.text
    if URL_PATTERN.match(text) or text.startswith("git+"):
        return _repository_or_url(token, role, via, None)
    if text.startswith(("gitlab:", "bitbucket:", "git@")):
        other = github_repository(text) or git_repository(text)
        return repository(other, role, text, via, token.start, token.end) if other is not None else None
    if text.startswith("github:") or (
        "/" in text and not text.startswith("@") and not text.startswith((".", "/", "~"))
    ):
        spec_repo = github_repository(text)
        return repository(spec_repo, role, text, via, token.start, token.end) if spec_repo is not None else None
    if text.startswith((".", "/", "~")) or text.endswith(".tgz"):
        return _local_path(text, role, via, token.start, token.end)
    spec = parse_npm_spec(text)
    return package(spec, role, text, via, token.start, token.end) if spec is not None else None


def _repository_or_url(token: Token, role: ReferenceRole, via: str, ref: str | None) -> Found | None:
    text = token.text
    spec = github_repository(text) or git_repository(text)
    if spec is not None:
        if ref is not None and spec.ref is None:
            spec = replace(spec, ref=ref)
        return repository(spec, role, text, via, token.start, token.end)
    url = text.removeprefix("git+")
    if URL_PATTERN.match(url):
        return url_reference(clean_url(url), role, via, token.start, token.end)
    if re.match(r"^[\w.-]+@[\w.-]+:[\w./-]+$", text):
        host = text.split("@", 1)[1].split(":", 1)[0].lower()
        return Found(
            ReferenceKind.GIT_REPOSITORY,
            role,
            text,
            f"{host}/{text.split(':', 1)[1].removesuffix('.git')}",
            via,
            token.start,
            token.end,
            ecosystem=host,
        )
    return None


def image_reference(text: str, role: ReferenceRole, via: str, start: int, end: int) -> Found | None:
    if not re.match(r"^[a-z0-9][a-z0-9._/:@-]*$", text) or text.startswith("-"):
        return None
    name, version = text, None
    if "@" in text:
        name, version = text.split("@", 1)
    elif ":" in text.rsplit("/", 1)[-1]:
        name, version = text.rsplit(":", 1)
    pin = PinState.PINNED if version is not None and version.startswith("sha256:") else PinState.UNPINNED
    return Found(
        ReferenceKind.CONTAINER_IMAGE,
        role,
        text,
        f"image:{name}",
        via,
        start,
        end,
        ecosystem="oci",
        name=name,
        version=version,
        pin=pin,
    )


_VERSION_MANAGERS = frozenset({"nvm", "fnm", "volta", "pyenv", "uv", "asdf", "mise", "rtx", "apt", "apt-get"})
_APT_PYTHON = re.compile(r"^python(3\.\d+)$")


def _version_manager(program: str, words: list[Token], via: str) -> list[Found]:
    """A runtime a version manager or the system package manager installs, with the version written."""
    verb = words[0].text
    rest = _positional(words[1:], set())
    role = ReferenceRole.DEPENDENCY
    found: list[Found] = []

    def add(name: str, version: str | None, token: Token) -> None:
        found.append(runtimes.runtime(name, version, role, token.text, via, token.start, token.end))

    if program in {"nvm", "fnm"} and verb in {"install", "use", "i"}:
        for token in rest[:1] or [words[0]]:
            add("node", token.text if token is not words[0] else None, token)
    elif program == "volta" and verb in {"install", "pin"}:
        for token in rest:
            name, _, version = token.text.partition("@")
            if name.lower() in runtimes.ALIASES:
                add(name, version or None, token)
    elif program == "pyenv" and verb in {"install", "global", "local", "shell"}:
        for token in rest[:1]:
            add("python", token.text, token)
    elif program == "uv" and verb == "python" and len(words) > 1 and words[1].text in {"install", "pin"}:
        for token in _positional(words[2:], set())[:1]:
            add("python", token.text, token)
    elif program == "asdf" and verb in {"install", "global", "local", "set"} and rest:
        if rest[0].text.lower() in runtimes.ALIASES:
            add(rest[0].text, rest[1].text if len(rest) > 1 else None, rest[0])
    elif program in {"mise", "rtx"} and verb in {"use", "install", "x", "exec"}:
        for token in rest:
            name, _, version = token.text.partition("@")
            if name.lower() in runtimes.ALIASES:
                add(name, version or None, token)
    elif program in {"apt", "apt-get"} and verb == "install":
        for token in rest:
            versioned = _APT_PYTHON.match(token.text)
            if versioned is not None:
                add("python", versioned.group(1), token)
    return found


def _other_package(ecosystem: str, token: Token, via: str) -> Found | None:
    text = token.text
    if not re.match(r"^[A-Za-z0-9@][A-Za-z0-9._/@+-]*$", text):
        return None
    name, version = (text.rsplit("@", 1) + [None])[:2] if "@" in text[1:] else (text, None)
    spec = PackageSpec(ecosystem, str(name), version, npm_pin(version))
    return package(spec, ReferenceRole.DEPENDENCY, text, via, token.start, token.end)


def _local_path(text: str, role: ReferenceRole, via: str, start: int, end: int) -> Found:
    return Found(ReferenceKind.LOCAL_PATH, role, text, posixpath.normpath(text), via, start, end)


def _flag_value(words: list[Token], names: set[str]) -> str | None:
    for index, token in enumerate(words):
        if token.text in names and index + 1 < len(words):
            return words[index + 1].text
        for name in names:
            if name.startswith("--") and token.text.startswith(name + "="):
                return token.text.split("=", 1)[1]
    return None


def _positional(words: list[Token], value_flags: set[str]) -> list[Token]:
    positional: list[Token] = []
    skip = False
    for token in words:
        if skip:
            skip = False
            continue
        if token.text.startswith("-") and token.text != "-":
            skip = token.text in value_flags and "=" not in token.text
            continue
        positional.append(token)
    return positional


def _unique(found: Iterable[Found]) -> list[Found]:
    seen: set[tuple[str, str, str, int]] = set()
    unique = []
    for item in found:
        key = (item.kind.value, item.role.value, item.target, item.start)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique
