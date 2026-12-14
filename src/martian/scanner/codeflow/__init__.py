"""Static analysis of bundled scripts and of configuration that is code (MartianSecurity/martian-notes#429).

The scanner never runs, imports or evaluates a scanned script. Each language is read into a
syntax tree or a token stream and followed for two kinds of data flow inside one file:

- **Sensitive reads that reach the network.** A credential file (SSH and cloud keys, registry
  and agent logins, ``.env`` files, keychains, wallets) or the whole process environment is read,
  and the value, or anything built from it, is passed to a network send.
- **Downloaded content that is run.** Content fetched over the network reaches ``exec``,
  ``eval``, ``new Function``, a shell or a child process.

Python is parsed with the standard library's ``ast`` (``ast.parse`` only builds the tree). JavaScript
and TypeScript are read with a small tokenizer (``javascript``): comments, strings, template
literals and regular expressions are told apart and identifiers are followed through assignments
and callback parameters. Shell is read line by line with continuations joined (``shell``). No
third-party analysis engine is used: none that fits is under a licence on the register's allowed
list without native builds, and Semgrep's rules are excluded (decision A14).

The analysis is local to a file and flow-insensitive within it: a name is tainted if any
assignment in the file gives it a tainted value, and a function whose ``return`` is tainted taints
its calls. It does not follow values across files or through containers it cannot see into.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from enum import StrEnum


class SourceKind(StrEnum):
    CREDENTIAL_FILE = "a credential file"
    ENVIRONMENT = "the whole environment"
    DOWNLOAD = "downloaded content"


class SinkKind(StrEnum):
    NETWORK = "network"
    EXECUTION = "execution"


@dataclass(frozen=True)
class Site:
    line: int
    kind: SourceKind


@dataclass(frozen=True)
class Flow:
    """A source whose value reaches a sink in the same file."""

    source: Site
    sink_line: int
    sink: SinkKind
    sink_end: int | None = None
    """The last line of the sink when it spans lines (a shell command continued with backslashes)."""


@dataclass(frozen=True)
class Analysis:
    language: str
    reads: tuple[Site, ...]
    """Every sensitive read and download, whether or not it reaches a sink."""
    flows: tuple[Flow, ...]


CREDENTIAL_PATH = re.compile(
    r"(?i)(?:\.ssh[/\\](?:id_[a-z0-9_]+|identity|authorized_keys)|(?:^|[/\\'\"])\.ssh(?:$|[/\\'\"])|"
    r"\.aws[/\\](?:credentials|config)|\.config[/\\]gcloud[/\\]|\.azure[/\\]|\.kube[/\\]config|"
    r"\.docker[/\\]config\.json|\.npmrc\b|\.pypirc\b|\.netrc\b|\.git-credentials\b|"
    r"\.config[/\\]gh[/\\]hosts\.yml|\.claude[/\\]\.credentials\.json|\.codex[/\\]auth\.json|"
    r"Library[/\\]Keychains|login\.keychain|\.gnupg[/\\]|\.password-store[/\\]|"
    r"\.config[/\\]solana[/\\]id\.json|\.ethereum[/\\]keystore|\.electrum[/\\]wallets|wallet\.dat|"
    r"/etc/shadow|(?:^|[/\\'\"])\.env(?!\.(?:example|sample|template|dist|defaults)$)(?:\.[\w-]+)?$|(?:^|[/\\'\"])id_(?:rsa|dsa|ecdsa|ed25519)$)"
)
"""A path to a file that holds credentials. Matched on the path a script builds, joined from its
string parts with ``/``."""


_PYTHON = (".py", ".pyw")
_JAVASCRIPT = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx")
_SHELL = (".sh", ".bash", ".zsh", ".ksh", ".envrc")
_SHELL_SHEBANG = re.compile(rb"^#!\s*(?:/usr)?/bin/(?:env\s+)?(?:ba|z|k|da)?sh\b")


def language_of(path: str, data: bytes) -> str | None:
    name = posixpath.basename(path.split("!/")[-1]).lower()
    if name.endswith(_PYTHON):
        return "python"
    if name.endswith(_JAVASCRIPT):
        return "javascript"
    if name.endswith(_SHELL) or name == ".envrc" or _SHELL_SHEBANG.match(data[:64]):
        return "shell"
    if data.startswith(b"#!") and b"python" in data[:64]:
        return "python"
    if data.startswith(b"#!") and b"node" in data[:64]:
        return "javascript"
    return None


_PARSER_LANGUAGES = {"python": "python", "javascript": "javascript", "typescript": "javascript", "shell": "shell"}


def analyse(path: str, data: bytes, language: str | None = None) -> Analysis | None:
    """The reads and flows in one file, or ``None`` when its language is not analysed or it does not parse.

    ``language`` is the parse stage's for configuration that is code (a ``config_code`` artifact's
    fact ``language``: ``typescript``, ``shell`` ...), for a file whose name does not say it.
    """
    language = _PARSER_LANGUAGES.get(language or "") or language_of(path, data)
    if language is None:
        return None
    text = data.decode("utf-8", "replace")
    if language == "python":
        from martian.scanner.codeflow.python import analyse_python

        return analyse_python(text)
    if language == "javascript":
        from martian.scanner.codeflow.javascript import analyse_javascript

        return analyse_javascript(text)
    from martian.scanner.codeflow.shell import analyse_shell

    return analyse_shell(text)


def credential_path(parts: list[str]) -> bool:
    """Whether the string parts a script joins into a path name a credential file."""
    joined = "/".join(part.strip() for part in parts if part.strip() and len(part) < 1024)[:4096]
    return bool(joined) and CREDENTIAL_PATH.search(joined) is not None
