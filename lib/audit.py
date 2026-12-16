"""Audit a run's blended prompt cache (character-agnostic).

Checks per scene: word cap, unblended text, template leaks, implant side,
implant presence in arm-visible framings, garment and environment preservation,
environment coverage, hair coverage per state, caption-distinctive detail in
face framings, and head/gaze contradictions. The facial-marker check compares
each prompt against the character's own caption instead of a hardcoded feature
list.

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

STOP = set("""the a an of in on at by from into over under up down out and or but no not
only when if as is are be been being was were do does did have has had will would can
could should may might must shall than then so such very more most other another all any
each every both few many some these those there here where which who whom whose what why
how it its this that he she they them his her hers their theirs you your i me my we our
her's she's it's""".split())

FORBID = re.compile(r"BASE SCENE|CHARACTER,|SCENE STATES|states=|preamble|markdown", re.I)
LEFT_BAD = re.compile(r"\bleft\b[^.;]{0,12}(prosthetic|chrome)|(prosthetic|chrome)\b[^.;]{0,15}her left", re.I)
RIGHT_ASSOC = re.compile(r"(chrome|prosthetic)[^.;]{0,12}right|right[- ](arm|hand)[^.;]{0,20}(chrome|prosthetic)", re.I)
IMPL = re.compile(r"prosthetic|chrome|mechanical|plating|metal", re.I)
HAIRANY = re.compile(r"\bbob\b|hair", re.I)
COVER = re.compile(r"bob|hair|scarf|hood", re.I)
REQ_FRAM = {"full", "waist", "overhead", "low_angle", "knees_up"}
FACE_FRAM = {"close", "extreme_close"}
BACKCAM = re.compile(r"glanc|over her shoulder\b|toward the camera|at the camera|into the lens", re.I)


def audit(blend, lib, caption, ids=None):
    """blend: {id: {"id", "scene", ...}}; lib: {id: entry}; caption: character caption text.
    ids: restrict the audit to these scene ids (partial caches)."""
    cap_tok = set(re.findall(r"[a-z]+", caption.lower())) - STOP
    fails, warns = [], []
    for i in (ids if ids is not None else sorted(lib)):
        e = blend.get(i)
        if not e:
            fails.append((i, "missing entry"))
            continue
        s = e["scene"]
        st = lib[i]["states"]
        hair_ov = e.get("hair_clause")
        if hair_ov is None:
            hair_ov = m.HAIR_SAFE.get(st["hair"], "")
        cl = m.clause(st, hair_ov)
        prompt = s + (", " + cl if cl else "")
        if not m.garment_tokens(s):
            if st["cloth"] in m.CLOTH_CLAUSE:
                prompt += ", " + m.CLOTH_CLAUSE[st["cloth"]]
            elif st["cloth"] != "hidden":
                warns.append((i, "scene names no garment and cloth state has no clause"))
        w = len(s.split())
        if w > 90:
            fails.append((i, f"{w} words"))
        if s.strip() == lib[i]["scene"].strip():
            fails.append((i, "unblended: identical to library scene"))
        mt = FORBID.search(s)
        if mt:
            fails.append((i, f"forbidden token '{mt.group(0)}'"))
        if LEFT_BAD.search(s) and not RIGHT_ASSOC.search(s):
            fails.append((i, f"implant on wrong side: '{LEFT_BAD.search(s).group(0)}'"))
        if st["framing"] in REQ_FRAM and not IMPL.search(s):
            warns.append((i, "no implant mention in arm-visible framing"))
        ns = m.norm(s)
        for g in m.garment_tokens(lib[i]["scene"]):
            if g not in ns:
                warns.append((i, f"garment token '{g}' dropped by blend"))
        for e2 in m.env_tokens(lib[i]["scene"]):
            if e2 not in ns:
                warns.append((i, f"env token '{e2}' dropped by blend"))
        if not m.env_tokens(m.norm(prompt)):
            warns.append((i, "no environment wording in prompt"))
        if st["framing"] == "extreme_close":
            pass  # hair is out of frame in extreme close-ups
        elif st["hair"] == "hidden":
            if re.search(r"\bbob\b", prompt, re.I):
                warns.append((i, "bob mentioned though hair hidden"))
        elif st["hair"] == "covered":
            if not COVER.search(prompt):
                warns.append((i, "no hair/cover mention"))
        elif not HAIRANY.search(prompt):
            warns.append((i, "no hair mention in full prompt"))
        if st["framing"] in FACE_FRAM and cap_tok:
            ptok = set(re.findall(r"[a-z]+", prompt.lower())) - STOP
            if not (ptok & cap_tok):
                warns.append((i, "no caption-distinctive detail in face framing"))
        if st["head"] == "back" and BACKCAM.search(s):
            warns.append((i, "back-of-head state vs camera-facing text"))
        if st["gaze"] == "hidden" and re.search(r"gaze|looking into|eyes directed", s, re.I):
            warns.append((i, "hidden gaze vs gaze text"))
    return fails, warns


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="run folder with scene_prompts.json")
    args = ap.parse_args()
    run = Path(args.input)
    lib = {e["id"]: e for e in
           json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}
    blend = {e["id"]: e for e in
             json.loads((run / "scene_prompts.json").read_text(encoding="utf-8"))}
    key = json.loads((run / "run.json").read_text(encoding="utf-8"))["key"]
    desc = run / f"char_{key}_description.txt"
    caption = desc.read_text(encoding="utf-8") if desc.exists() else ""
    fails, warns = audit(blend, lib, caption)
    print("FAILS:", fails if fails else "none")
    print(f"WARNINGS ({len(warns)}):")
    for w in warns:
        print("   ", w)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()