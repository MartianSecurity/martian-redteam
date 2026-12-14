"""Who answers an analysis request.

- :class:`RecordedAnalyst`: answers recorded from real runs, keyed by the request's digest, for tests
  and the accuracy gate. A request it does not hold is not answered, never made up.
- :class:`RecordingAnalyst`: passes requests to another analyst and keeps every answer, to record them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from martian.scanner.assess.model import AnalysisAnswer, AnalysisRequest


class AnalysisUnavailable(Exception):
    """No answer for this request. ``reason`` goes into the coverage as the pass's reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class AnalysisNotAllowed(AnalysisUnavailable):
    """The backend refused: the organisation's setting does not allow sending content to a model."""

    def __init__(self, detail: str = "") -> None:
        super().__init__("not_allowed", detail)


class AnalysisBudgetExhausted(AnalysisUnavailable):
    """The scan's analysis allowance is spent."""

    def __init__(self, detail: str = "") -> None:
        super().__init__("budget", detail)


class Analyst(Protocol):
    def analyse(self, request: AnalysisRequest) -> AnalysisAnswer:
        """The answer, or :class:`AnalysisUnavailable` with the reason there is none."""
        ...


@dataclass
class RecordedAnalyst:
    """Answers from recordings, by request digest. A request it does not hold is ``not_recorded``."""

    answers: Mapping[str, Mapping[str, Any]]
    asked: list[str] = field(default_factory=list)

    def analyse(self, request: AnalysisRequest) -> AnalysisAnswer:
        digest = request.digest
        self.asked.append(digest)
        recorded = self.answers.get(digest)
        if recorded is None:
            raise AnalysisUnavailable("not_recorded", f"no recorded answer for request {digest[:12]}")
        return AnalysisAnswer.from_json(recorded)


@dataclass
class RecordingAnalyst:
    """Asks ``inner`` and keeps each answer with its request, so a live run can be replayed later."""

    inner: Analyst
    label: str = ""
    kept: list[dict[str, Any]] = field(default_factory=list)

    def analyse(self, request: AnalysisRequest) -> AnalysisAnswer:
        answer = self.inner.analyse(request)
        self.kept.append(
            {
                "request_sha256": request.digest,
                "sample": self.label,
                "kind": request.kind,
                "subject": request.subject,
                "pass_index": request.pass_index,
                "answer": answer.to_json(),
            }
        )
        return answer


def load_answers(path: Path) -> dict[str, Mapping[str, Any]]:
    """Recorded answers by request digest, from a file of ``{"answers": [{"request_sha256", "answer"}, ...]}``."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    return {item["request_sha256"]: item["answer"] for item in data.get("answers", [])}
