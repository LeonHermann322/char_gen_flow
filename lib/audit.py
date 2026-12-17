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
IMPL = re.compile(r"prosthetic|chrome|mechanical|plating|metal", re.I)
# materials can describe setting ("velvet shadows"), not just clothing: excluded from
# the nudity-contradiction check
MATERIALS = frozenset(("velvet", "satin", "linen", "denim", "leather", "wool",
                       "cashmere", "flannel", "quilted"))
NUDE_WORDS = re.compile(r"nude|nudity|naked|bare skin|bare shoulder|bare back|bare chest|"
                        r"bare leg|bare arm|no clothes|no clothing|without clothing|"
                        r"unclothed", re.I)
HAIRANY = re.compile(r"\bbob\b|hair", re.I)
COVER = re.compile(r"bob|hair|scarf|hood", re.I)
REQ_FRAM = {"full", "waist", "overhead", "low_angle", "knees_up"}
FACE_FRAM = {"close", "extreme_close"}
BACKCAM = re.compile(r"glanc|over her shoulder\b|toward the camera|at the camera|into the lens", re.I)


def audit(blend, lib, caption, ids=None):
    """blend: {id: {"id", "scene", ...}}; lib: {id: entry}; caption: character caption text.
    ids: restrict the audit to these scene ids (partial caches)."""
    cap_tok = set(re.findall(r"[a-z]+", caption.lower())) - STOP
    cap_impl = bool(m.IMPL_CAP.search(caption))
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
        if w > 140:
            fails.append((i, f"{w} words"))
        if s.strip() == lib[i]["scene"].strip():
            fails.append((i, "unblended: identical to library scene"))
        mt = FORBID.search(s)
        if mt:
            fails.append((i, f"forbidden token '{mt.group(0)}'"))
        if cap_impl and st["framing"] in REQ_FRAM and not IMPL.search(s):
            warns.append((i, "no implant mention in arm-visible framing"))
        if cap_impl and IMPL.search(s) and not re.search(r"\b(left|right)\b", s, re.I):
            warns.append((i, "implant mentioned without a character side"))
        if cap_impl and IMPL.search(s):
            mm = re.search(r"\b(right|left)\s+(?:(?:fore)?arm|hand|leg|thigh|foot|"
                           r"fingers?|shoulder|wrist)", caption, re.I)
            if mm:
                cap_side = mm.group(1).lower()
                for sent in re.split(r"[.;]", s):
                    if not IMPL.search(sent):
                        continue
                    impl_spans = [im.start() for im in IMPL.finditer(sent)]
                    bad = [w.group(1).lower() for w in
                           re.finditer(r"(?<!viewer's )\b(left|right)\b", sent, re.I)
                           if w.group(1).lower() != cap_side
                           and any(abs(w.start() - p) <= 25 for p in impl_spans)]
                    if bad:
                        fails.append((i, f"implant side '{bad[0]}' contradicts caption "
                                         f"'{cap_side}'"))
                    break
        ns = m.norm(s)
        for g in m.garment_tokens(lib[i]["scene"]):
            if g not in ns:
                warns.append((i, f"garment token '{g}' dropped by blend"))
        for e2 in m.env_tokens(lib[i]["scene"]):
            if e2 not in ns:
                warns.append((i, f"env token '{e2}' dropped by blend"))
        if not m.env_tokens(m.norm(prompt)):
            warns.append((i, "no environment wording in prompt"))
        if (cap_impl and m.covering_tokens(lib[i]["scene"])
                and IMPL.search(s) and m.IMPL_FULL.search(s)):
            warns.append((i, "covered limb described at full implant length"))
        if st.get("cloth") == "nude":
            contra = [g for g in m.garment_tokens(s) if g not in MATERIALS]
            if contra:
                fails.append((i, "nudity contradicted by garment wording"))
            elif not NUDE_WORDS.search(s):
                fails.append((i, "nude scene without nudity wording"))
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
    lib = m.apply_overrides(lib, run)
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