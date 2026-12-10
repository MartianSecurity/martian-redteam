"""The model requests one run sends, and the time left to send them.

A logical model call can send more than one request: the transport asks again after a provider
error or a refused response format. A run that wants those counted, and its deadline applied to
them, sets :data:`OUTBOUND` around the call; the transport reads it for every request it sends.
``asyncio.to_thread`` copies the context, so a request sent from a worker thread sees it too.
Outside a run (an eval suite) nothing is set, and the transport behaves as before.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextvars import ContextVar


class DeadlinePassed(Exception):
    """The run's time ran out, so no further request is sent."""


class Outbound:
    """``deadline`` is a reading of ``clock``, or ``None`` for a run with no time limit."""

    def __init__(self, deadline: float | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.deadline = deadline
        self.requests = 0
        self._clock = clock
        self._lock = threading.Lock()

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - self._clock()

    def sending(self, timeout: float) -> float:
        """Count a request about to be sent, and return its timeout: ``timeout``, or the run's time
        left when that is shorter. Raises :class:`DeadlinePassed` when no time is left."""
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            raise DeadlinePassed
        with self._lock:
            self.requests += 1
        return timeout if remaining is None else min(timeout, remaining)


OUTBOUND: ContextVar[Outbound | None] = ContextVar("martian_outbound", default=None)
