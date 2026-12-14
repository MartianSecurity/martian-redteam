"""The reference findings that need no outside request: the references stage reports them offline too.

- ``pinning.unpinned_findings``: packages a client installs or starts without one version (#437).
- ``pins.offline_pin_findings``: repositories a client runs at a movable ref, commit pins on hosts not
  known to refuse branches named like commits, and client versions that do not verify pins (#439).
- ``images.unpinned_image_findings``: images a client or a build pulls by tag, not digest (#441).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from martian.scanner.artifacts import Reference
from martian.scanner.findings.model import Finding
from martian.scanner.resolvers.images import unpinned_image_findings
from martian.scanner.resolvers.pinning import unpinned_findings
from martian.scanner.resolvers.pins import offline_pin_findings


def offline_findings(
    references: Sequence[Reference],
    files: Mapping[str, bytes],
    *,
    client_versions: Mapping[str, str] | None = None,
) -> tuple[Finding, ...]:
    """Every level-0 to level-2 reference finding, from the references and the scanned bytes alone.

    ``client_versions`` names the client versions that load the add-on, where the caller knows them.
    """
    return (
        *unpinned_findings(references, files),
        *offline_pin_findings(references, files, client_versions),
        *unpinned_image_findings(references, files),
    )
