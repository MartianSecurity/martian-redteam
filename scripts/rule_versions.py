"""Show each rule pack's version and content hash, or record a new version (MartianSecurity/martian-notes#516).

    uv run python scripts/rule_versions.py                      # each pack: version, recorded and current hash
    uv run python scripts/rule_versions.py record PACK "what changed"

``record`` adds the next version of PACK to ``src/martian/scanner/rules/versions.json`` with the pack's
current content hash and the text given; a pack without an entry gets version 1. It refuses to record a
pack whose content did not change. ``docs/scanner.md`` describes versions and the changelog.
"""

from __future__ import annotations

import json
import sys

from martian.scanner.rules import PACKS_DIR
from martian.scanner.rules.checks import CHECKS
from martian.scanner.rules.format import load_pack
from martian.scanner.rules.versions import VERSIONS_PATH, content_parts, content_sha256, parse_versions


def current() -> dict[str, tuple[str, tuple[str, ...]]]:
    raw = json.loads(VERSIONS_PATH.read_text("utf-8"))
    histories = parse_versions(raw)
    found = {}
    for path in sorted(PACKS_DIR.glob("*.yaml")):
        pack = load_pack(path, CHECKS)
        inputs = histories[pack.pack_id].inputs if pack.pack_id in histories else ()
        found[pack.pack_id] = (content_sha256(content_parts(pack, CHECKS, inputs)), inputs)
    return found


def main(argv: list[str]) -> int:
    raw = json.loads(VERSIONS_PATH.read_text("utf-8"))
    histories = parse_versions(raw)
    hashes = current()
    if not argv:
        for pack, (digest, _) in hashes.items():
            history = histories.get(pack)
            if history is None:
                print(f"{pack}: no version recorded; current {digest}")
                continue
            state = "unchanged" if history.latest.sha256 == digest else f"CHANGED, now {digest}"
            print(f"{pack}: version {history.latest.version} {history.latest.sha256} {state}")
        return 0
    if len(argv) != 3 or argv[0] != "record" or not argv[2].strip():
        print(__doc__, file=sys.stderr)
        return 2
    pack, changes = argv[1], " ".join(argv[2].split())
    if pack not in hashes:
        print(f"no pack {pack} in {PACKS_DIR}", file=sys.stderr)
        return 2
    digest = hashes[pack][0]
    entry = raw["packs"].setdefault(pack, {"releases": []})
    releases = entry["releases"]
    if releases and releases[-1]["sha256"] == digest:
        print(f"{pack} has not changed since version {releases[-1]['version']}", file=sys.stderr)
        return 1
    releases.append({"version": len(releases) + 1, "sha256": digest, "changes": changes})
    raw["packs"] = dict(sorted(raw["packs"].items()))
    VERSIONS_PATH.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{pack}: version {len(releases)} {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
