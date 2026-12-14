"""A skill folder of a GitHub repository, fetched as the skills installer would take it.

1. Without a ref, ``GET /repos/{owner}/{repo}`` for the default branch: the installer takes its head.
2. ``GET /repos/{owner}/{repo}/commits/{ref}`` for the commit the ref is at now. That commit is what is
   fetched and recorded.
3. ``GET /repos/{owner}/{repo}/git/trees/{commit}?recursive=1`` for the files under the skill's folder. A
   tree GitHub cut short is refused: the scan would not be of the whole folder.
4. Each file from ``raw.githubusercontent.com`` at the commit, checked against the git blob id the tree
   names, so a file is exactly the one the commit holds. A link in the tree is not followed and is named in
   ``resolved`` (``links_not_followed``); a submodule is named as well (``submodules_not_fetched``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from martian.scanner.resolvers.github import API
from martian.scanner.resolvers.session import Session
from martian.scanner.sources import (
    MAX_FILE_BYTES,
    MAX_FILES,
    MAX_TOTAL_BYTES,
    Fetched,
    SourceError,
    answer_of,
    body_of,
    safe_relative,
    write_file,
)

RAW = "https://raw.githubusercontent.com"


def git_blob_id(data: bytes) -> str:
    """The id git gives a file's bytes: SHA-1 over ``blob <size>\\0`` and the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def fetch_skill(spec: Mapping[str, Any], session: Session, root: Path) -> Fetched:
    repository = str(spec["repository"])
    owner, repo = repository.split("/", 1)
    folder = str(spec.get("path") or "").strip("/")
    ref = spec.get("ref")
    recheck = session.settings.recheck
    receipts = []
    base = f"{API}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
    default_branch = None
    if not ref:
        exchange = session.ask("github", base)
        data = answer_of(exchange, f"The repository {repository}")
        default_branch = data.get("default_branch") if isinstance(data, dict) else None
        if not isinstance(default_branch, str) or not default_branch:
            raise SourceError("source_unexpected", f"{repository} names no default branch", retryable=False)
        receipts.append(
            session.receipt(exchange, f"{repository}'s default branch is {default_branch}", recheck.mutable)
        )
        ref = default_branch
    exchange = session.ask("github", f"{base}/commits/{quote(str(ref), safe='')}")
    data = answer_of(exchange, f"The ref {ref} of {repository}")
    commit = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(commit, str) or len(commit) != 40:
        raise SourceError("source_unexpected", f"{repository} at {ref} named no commit", retryable=False)
    receipts.append(session.receipt(exchange, f"{repository} at {ref} is commit {commit}", recheck.mutable))
    exchange = session.ask("github", f"{base}/git/trees/{commit}?recursive=1")
    tree = answer_of(exchange, f"The file tree of {repository} at {commit[:12]}")
    if not isinstance(tree, dict) or not isinstance(tree.get("tree"), list):
        raise SourceError("source_unexpected", "The file tree is not in the shape GitHub documents", retryable=False)
    if tree.get("truncated"):
        raise SourceError("source_too_large", f"GitHub cut the file tree of {repository} short", retryable=False)
    prefix = f"{folder}/" if folder else ""
    files: list[tuple[str, str, int]] = []
    links = submodules = 0
    for item in tree["tree"]:
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, str) or not path.startswith(prefix) or path == folder:
            continue
        if item.get("type") == "commit":
            submodules += 1
        elif item.get("type") == "blob" and item.get("mode") == "120000":
            links += 1
        elif item.get("type") == "blob":
            size = item.get("size")
            blob = item.get("sha")
            if not isinstance(size, int) or not isinstance(blob, str):
                raise SourceError("source_unexpected", f"{path} has no size or id in the tree", retryable=False)
            if size > MAX_FILE_BYTES:
                raise SourceError("source_too_large", f"{path} is larger than {MAX_FILE_BYTES} bytes", retryable=False)
            files.append((safe_relative(path[len(prefix) :]), blob, size))
    if not files:
        raise SourceError(
            "source_not_found",
            f"{repository} has no files under {folder or 'its root'} at {commit[:12]}",
            retryable=False,
        )
    if len(files) > MAX_FILES or sum(size for _, _, size in files) > MAX_TOTAL_BYTES:
        raise SourceError(
            "source_too_large",
            f"The skill folder holds more than {MAX_FILES} files or {MAX_TOTAL_BYTES} bytes",
            retryable=False,
        )
    receipts.append(
        session.receipt(
            exchange,
            f"The tree at {commit[:12]} holds {len(files)} files under {folder or 'the root'}",
            recheck.mutable,
        )
    )
    for relative, blob, _size in files:
        path = f"{prefix}{relative}"
        url = f"{RAW}/{quote(owner, safe='')}/{quote(repo, safe='')}/{commit}/{quote(path)}"
        data_bytes = body_of(
            session.ask("web", url, headers={"Accept": "*/*"}, max_bytes=MAX_FILE_BYTES), path, limit=MAX_FILE_BYTES
        )
        if git_blob_id(data_bytes) != blob:
            raise SourceError("source_integrity", f"{path} is not the file the commit's tree names", retryable=True)
        write_file(root, relative, data_bytes)
    resolved: dict[str, Any] = {
        "repository": repository,
        "path": folder,
        "ref": str(ref),
        "commit": commit,
        "default_branch": default_branch is not None,
        "files": len(files),
    }
    if links:
        resolved["links_not_followed"] = links
    if submodules:
        resolved["submodules_not_fetched"] = submodules
    return Fetched(root, "skill", resolved, tuple(receipts))
