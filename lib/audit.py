"""Audit a run's blended prompt cache (character-agnostic).

Structural checks only, per the 2026-12-19 decision to remove every hardcoded
wording check: missing cache entries, the word cap, unblended text (identical to
the library scene), and template-echo leakage (instruction markers appearing in
the prompt). Content quality (garment/env preservation, pose, implant, nudity)
is judged by vision-based curation audits, not regexes.

Standalone use:  python lib/audit.py -i <run folder>
Exits non-zero when any check fails; warnings are printed but informational.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import prompts as m  # noqa: E402

# instruction-template markers that must never leak into a blended prompt
FORBID = re.compile(r"BASE SCENE|CHARACTER,|SCENE STATES|states=|preamble|markdown", re.I)
WORD_CAP = 140


def audit(blend, lib, ids=None):
    """blend: {id: {"id", "scene", ...}}; lib: {id: entry}.
    ids: restrict the audit to these scene ids (partial caches)."""
    fails, warns = [], []
    for i in (ids if ids is not None else sorted(lib)):
        e = blend.get(i)
        if not e:
            fails.append((i, "missing entry"))
            continue
        s = e["scene"]
        w = len(s.split())
        if w > WORD_CAP:
            fails.append((i, f"{w} words"))
        if s.strip() == lib[i]["scene"].strip():
            fails.append((i, "unblended: identical to library scene"))
        mt = FORBID.search(s)
        if mt:
            fails.append((i, f"forbidden token '{mt.group(0)}'"))
    return fails, warns


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="run folder with scene_prompts.json")
    args = ap.parse_args()
    run = Path(args.input)
    lib = {e["id"]: e for e in
           json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}
    lib = m.apply_overrides(lib, run)
    blend = {e["id"]: e for e in
             json.loads((run / "scene_prompts.json").read_text(encoding="utf-8"))}
    fails, warns = audit(blend, lib)
    print("FAILS:", fails if fails else "none")
    print(f"WARNINGS ({len(warns)}):")
    for w in warns:
        print("   ", w)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()