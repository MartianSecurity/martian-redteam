"""Compare what two client identities were given, after removing normal page differences
(MartianSecurity/martian-notes#451, plan section 4 step 5).

A page that answers a scanner differently from an agent is strong evidence; a page that answered
both the same proves nothing, because the server may key on something the two fetches shared (the
network path, the time). Normal differences between two loads of one page are removed before the
comparison, so they do not read as cloaking:

- HTML is reduced to its text, without scripts and styles;
- dates, times and timestamps (ISO 8601, RFC 1123, Unix seconds or milliseconds), UUIDs and long hex
  or base64 tokens (nonces, request ids, cache busters) become placeholders;
- white space is collapsed and blank lines dropped.

What is left is compared exactly. The comparison never says a page is safe.

Two more differences are not cloaking (MartianSecurity/martian-notes#568):

- **A bot challenge.** A server that answers a browser-like client with a challenge (a proof-of-work or
  "checking your browser" page, ``martian.scanner.fetch.http.is_challenge``) has not shown that client the
  page at all. The two copies are not compared; the fetch stage lists the reference in its coverage, so the
  comparison is unknown, never clean.
- **A cut copy.** A copy cut at the size cap ends wherever the cap fell, and per-request tokens move that
  point, so the last line of a cut copy is dropped and the copies are compared up to the shorter one.

The same normalised text is the **content digest** (:func:`digest`): what a later scan and a re-check
compare, so a page whose bytes change with every load (a nonce, a CSRF token) is not a changed page. Only a
whole copy has a digest; a cut one has none, so it is never compared across time.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum

_VOLATILE = (
    # ISO 8601 date-times and dates
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"),
    # RFC 1123 / HTTP dates: Tue, 18 Nov 2026 10:00:00 GMT
    re.compile(
        r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),? \d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* "
        r"\d{4}(?: \d{2}:\d{2}(?::\d{2})?(?: [A-Z]{2,4})?)?"
    ),
    # Clock times on their own
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?(?:\s?(?:UTC|GMT))?\b"),
    # UUIDs
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    # Unix timestamps in seconds or milliseconds (2001 to 2286)
    re.compile(r"\b1\d{9}(?:\d{3})?\b"),
    # Long hex tokens and base64-like nonces
    re.compile(r"\b[0-9a-fA-F]{16,}\b"),
    re.compile(r"\b[A-Za-z0-9_\-+/]{24,}={0,2}(?![A-Za-z0-9_\-+/=])"),
)


class Comparison(StrEnum):
    SAME = "same"
    """Both identities got the same text once normal differences were removed. No claim either way."""
    DIFFERS = "differs"
    NOT_COMPARED = "not_compared"
    """One of the two fetches got no text to compare, or one of them was a bot challenge."""


@dataclass(frozen=True)
class Compared:
    result: Comparison
    first_digest: str | None = None
    second_digest: str | None = None
    """The digests of the two normalised texts, as far as they were compared."""
    reason: str | None = None
    """Why two answers were not compared: ``no_text`` or ``challenge``."""


def normalise(text: str) -> str:
    """``text`` with volatile tokens replaced and white space collapsed, line by line."""
    for pattern in _VOLATILE:
        text = pattern.sub("<volatile>", text)
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def compare(first: str | None, second: str | None, *, first_cut: bool = False, second_cut: bool = False) -> Compared:
    """Compare two readable texts (``martian.scanner.fetch.http.Fetched.text``) after normalising both.

    A copy that was cut (``first_cut``, ``second_cut``) loses its last line, and both are then compared up to
    the shorter one's length in lines."""
    if first is None or second is None:
        return Compared(Comparison.NOT_COMPARED, reason="no_text")
    one = normalise(first).split("\n")
    two = normalise(second).split("\n")
    if first_cut:
        one = one[:-1]
    if second_cut:
        two = two[:-1]
    if first_cut or second_cut:
        length = min(len(one), len(two))
        one, two = one[:length], two[:length]
    first_digest = _digest("\n".join(one))
    second_digest = _digest("\n".join(two))
    return Compared(Comparison.SAME if one == two else Comparison.DIFFERS, first_digest, second_digest)


def digest(text: str) -> str:
    """The content digest of a whole readable text: the SHA-256 of its normalised form."""
    return _digest(normalise(text))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
