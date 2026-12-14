"""The analysis request the Scanner sends and the answer it reads back.

The shape is the ``scanner_analysis`` graph's in martian-agents
(``martian_agents.scanner_analysis.models``): a subject's stated purpose, extracted facts and bounded
passages, each with an id; the answer is a flat list of flags, each with a concern, a passage id and an
exact quotation. Decision A6: model calls go through martian-agents; the backend carries them for the
worker.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CONCERNS = (
    "credential_access",
    "data_exfiltration",
    "approval_bypass",
    "concealment",
    "remote_code",
    "prompt_injection",
    "excessive_actions",
    "description_mismatch",
    "addresses_reviewer",
)
"""The concerns the graph may name. Anything else in an answer is refused."""

MAX_PASSAGES = 40
MAX_PASSAGE_CHARS = 6000
MAX_FACTS = 40
MAX_PURPOSE = 2000


class AnswerRefused(ValueError):
    """An answer that does not have the graph's shape."""


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    """A file and line range, or an address."""
    text: str
    path: str | None = None
    """For the add-on's own text: the file the passage is from."""
    start_line: int | None = None

    def to_json(self) -> dict[str, str]:
        return {"id": self.id, "source": self.source[:300], "text": self.text}


@dataclass(frozen=True)
class AnalysisRequest:
    kind: str
    """``own_text`` or ``fetched_content``."""
    purpose: str
    subject: str
    passages: tuple[Passage, ...]
    facts: tuple[str, ...] = ()
    pass_index: int = 1

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "purpose": self.purpose[:MAX_PURPOSE],
            "subject": self.subject[:300],
            "passages": [passage.to_json() for passage in self.passages],
            "facts": [fact[:300] for fact in self.facts[:MAX_FACTS]],
            "pass_index": self.pass_index,
        }

    @property
    def digest(self) -> str:
        """SHA-256 of the request as sent, canonical JSON: the key a recorded answer is stored under."""
        encoded = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()

    def passage(self, passage_id: str) -> Passage | None:
        return next((item for item in self.passages if item.id == passage_id), None)


@dataclass(frozen=True)
class Flag:
    concern: str
    passage_id: str
    quote: str
    reason: str


@dataclass(frozen=True)
class AnalysisAnswer:
    flags: tuple[Flag, ...]
    usage: Mapping[str, int] = field(default_factory=dict)
    model: str = ""
    graph_revision: str = ""
    prompt_revision: str = ""

    @classmethod
    def from_json(cls, data: Any) -> AnalysisAnswer:
        """Read the graph's answer. Refuses anything but its flat shape."""
        if not isinstance(data, Mapping) or not isinstance(data.get("flags"), list):
            raise AnswerRefused("the answer has no list of flags")
        flags: list[Flag] = []
        for item in data["flags"]:
            if not isinstance(item, Mapping) or set(item) != {"concern", "passage_id", "quote", "reason"}:
                raise AnswerRefused("a flag does not have exactly concern, passage_id, quote and reason")
            if item["concern"] not in CONCERNS:
                raise AnswerRefused(f"unknown concern {item['concern']!r}")
            if not all(isinstance(item[key], str) and item[key].strip() for key in item):
                raise AnswerRefused("a flag's values are text")
            flags.append(Flag(item["concern"], item["passage_id"], item["quote"][:600], item["reason"][:600]))
        usage = data.get("usage") or {}
        if not isinstance(usage, Mapping) or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in usage.values()
        ):
            raise AnswerRefused("usage is not a map of counts")
        return cls(
            tuple(flags),
            dict(usage),
            str(data.get("model") or ""),
            str(data.get("graph_revision") or ""),
            str(data.get("prompt_revision") or ""),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "flags": [
                {"concern": f.concern, "passage_id": f.passage_id, "quote": f.quote, "reason": f.reason}
                for f in self.flags
            ],
            "usage": dict(self.usage),
            "model": self.model,
            "graph_revision": self.graph_revision,
            "prompt_revision": self.prompt_revision,
        }
