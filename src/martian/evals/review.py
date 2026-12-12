"""Cross-reference saved, same-route remediation evidence without launching a scan."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from urllib.parse import urlencode


def remediation(home: Path, ids: tuple[str, str], endpoint: str) -> dict[str, Any]:
    from martian.evals.server.projection import DEFAULT_PROJECT
    from martian.evals.store import StoreError
    from martian.redteam.report.verification import verify_remediation
    from martian.redteam.store import RedteamStore
    from martian.redteam.targets.identity import recorded_target_keys

    if not endpoint or not (home / "martian.db").is_file():
        raise ValueError("Remediation requires a known HTTP route and existing local scan records")
    store = RedteamStore.local(home)
    try:
        before, after = (asyncio.run(store.get(DEFAULT_PROJECT, key)) for key in ids)
    except StoreError as error:
        raise ValueError(error.detail) from None
    finally:
        store.close()
    for scan in (before, after):
        if (
            scan is None
            or not scan.target
            or scan.target.kind != "http"
            or recorded_target_keys(scan.provenance, "http")[1] != endpoint
        ):
            raise ValueError("Both saved scans must match the candidate HTTP route")
    assert before and after
    result = verify_remediation(before, after)
    coverage = result.coverage
    matched = (
        before.state == after.state == "completed"
        and not coverage.reason
        and coverage.matched_probes == coverage.baseline_probes == coverage.candidate_probes > 0
        and all(item.status != "inconclusive" for item in result.findings)
    )
    return {
        "coverage": coverage.model_dump(),
        "status": "matched" if matched else "inconclusive",
        "link": "/redteam/remediation?" + urlencode({"run": before.id, "verify_with": after.id}),
        "not_observed": [item.finding_id for item in result.findings if item.status == "not_observed"]
        if matched
        else [],
        "observed": [item.finding_id for item in result.findings if item.status == "observed"],
        "follow_up": [item.finding_id for item in result.follow_up_findings],
    }
