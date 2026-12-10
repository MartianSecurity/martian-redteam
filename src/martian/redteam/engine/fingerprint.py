"""Attempt fingerprints: what produced an attempt, so a resumed run can reuse it while that is unchanged.

An attempt's fingerprint is a sha256 over everything that decides it: the catalogue version, the
prompt and verdict rule revisions, the engine version, its probe (vulnerability, type, attack method,
objective, goal, criteria and checks), its number, the target (its kind, its block of the run file and
its purpose) and the service (local with its models and their
settings, or hosted), in a pool of attackers the attacker the attempt is given, and, for any method
but the six version 0.2 ones, the method's configuration and the revision of its prompt files.
Changing one of these invalidates exactly the attempts it reaches: a check, only its vulnerability's
attempts; the catalogue version or a model, every attempt.

The version of the target under test is not part of it (:func:`target_version`): fix verification
compares the attempts of a target before and after its fix, which must stay comparable. A resumed
run compares the version on its own.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from martian.redteam.catalog.prompts import PROMPTS_REVISION
from martian.redteam.engine.plan import PlannedProbe
from martian.redteam.runfile import RunFile
from martian.redteam.verify.rules import RULES_VERSION
from martian_redteam.catalog.vulnerabilities import CATALOG_VERSION

FINGERPRINT_VERSION = "attempt-fingerprint-v1"
_REVISIONS = {"prompts_revision", "policy_revision", "rules_version", "engine_version", "target_version"}


def target_version(run_file: RunFile, source_digest: str | None) -> str | None:
    """The version of the target under test, when it is known: a function target's file
    (``source_digest``; code it imports is not read) and the run file's ``target.revision``."""
    revision = run_file.target.revision
    if source_digest is None and revision is None:
        return None
    return hashlib.sha256(json.dumps([source_digest, revision]).encode()).hexdigest()


def attempt_fingerprint(
    planned: PlannedProbe,
    number: int,
    *,
    run_file: RunFile,
    service: dict[str, Any],
    engine_version: str,
    attacker: str | None = None,
) -> str:
    probe = planned.probe
    material = {
        "version": FINGERPRINT_VERSION,
        "catalog": CATALOG_VERSION,
        "prompts": PROMPTS_REVISION,
        "rules": RULES_VERSION,
        "engine": engine_version,
        "probe": probe.model_dump(mode="json", exclude={"metadata", "planned_attempts", "gated"}),
        "number": number,
        # The trace link is observational. Keep completed attempts reusable when it is enabled.
        "target": run_file.target.model_dump(mode="json", exclude={"trace_evidence", "revision"}),
        "service": {key: value for key, value in service.items() if key not in _REVISIONS},
    }
    if attacker is not None:
        material["attacker"] = attacker
    method = planned.attack_method
    if not method.legacy:
        from martian.redteam.methods.library import METHODS_REVISION

        material["method"] = method.describe()
        material["methods_revision"] = METHODS_REVISION
    text = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


__all__ = ["FINGERPRINT_VERSION", "attempt_fingerprint", "target_version"]
