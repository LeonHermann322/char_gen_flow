#!/usr/bin/env python3
"""Step 4 of char_gen_flow: caption curated training images.

-i/--input   curated image folder (the keepers picked from a sheet run)
-o/--output  captioned folder: the images plus trigger-prefixed .txt sidecars,
             self-contained for LoRA training
--trigger    trigger word for the captions; if omitted it is read from --run
--run        run folder (source of the trigger word via its run.json)
--limit N    caption only the first N images
--overwrite  re-caption images that already have a sidecar
--model      vision model override (default FP16 Qwen3-VL-4B-Instruct)

Captioning rule (character-agnostic): captions mention only what varies image to
image (shot type, angle, pose, expression, gaze, head orientation, clothing,
background, lighting) and omit everything inherent to the person, which binds to
the trigger word. A cleaner net removes gendered pronouns/nouns and identity or
implant vocabulary the VL may still leak.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import comfy  # noqa: E402

IN_DIR_SUB = "cap_ds"                 # staging subfolder inside ComfyUI input

INSTRUCTION = (
    "Describe this photograph for a LoRA training caption. Mention ONLY attributes that "
    "vary from image to image for this person: shot type (close-up / bust / waist-up / "
    "full-body), camera angle, pose, facial expression, gaze direction and head "
    "orientation, clothing and accessories, background or setting, and lighting. Omit "
    "everything inherent to the person that "
    "would look the same in every photograph of them - facial structure, hair, skin, "
    "body build, age, gender, ethnicity, and any permanent feature or device on the "
    "body - so that it binds to the trigger word instead of the caption; never refer "
    "to it indirectly either (e.g. as 'the metallic limb' or 'the device'). "
    "Refer to the person only as 'the person' or 'the subject'; never use pronouns "
    "(she/her/he/his) or gendered nouns (woman/man). "
    "Write 2-4 short prose sentences. No lists, no preamble, no markdown."
)

# safety net: identity vocabulary that must not survive into sidecars
IDENT_NOUNS = re.compile(
    r"\b(woman|women|girl|girls|lady|ladies|female|man|men|boy|boys|male)\b", re.I)
IDENT_PRONOUNS = re.compile(r"\b(she|her|hers|he|him|his)\b", re.I)
IDENT_PHRASES = re.compile(
    r"\b(freckle[sd]?|skin[- ]?tone|skin|face shape|jawline|cheekbone[s]?|eyes?|eyebrow[s]?|"
    r"iris|pupil[s]?|hair|curly|wavy|kinked|coily|straight hair|blonde|blond|brunette|"
    r"auburn|ginger|redhead|ponytail|bun|braid[s]?|dreadlock[s]?|bob cut|bangs|fringe|"
    r"beard|moustache|stubble|makeup|lipstick|eyeliner|mascara|glasses|sunglasses|"
    r"young|youthful|elderly|middle[- ]aged|teenager|toddler|aged|age|ethnicity|"
    r"caucasian|asian|african|latina|latino|beautiful|pretty|handsome|attractive|"
    r"gorgeous|cute|striking|prosthetic\w*|implant\w*|cybernetic\w*|mechanical\w*|"
    r"robotic\w*|chrome|platinum|silver\s+(?:bob|hair|strand|lock|wave|tinge)|"
    r"grey\s+(?:bob|hair|roots|strand)|gray\s+(?:bob|hair|roots|strand)|\bbob\b)\b", re.I)
# implant phrases are removed whole, so no residual "arm" keeps describing the prosthesis
IDENT_IMPLANT = re.compile(
    r"\b(?:(?:their|the|her|his|person's|subject's)\s+)?"
    r"(?:(?:(?:chrome|metallic|metal|mechanical|cybernetic|prosthetic|robotic)\s+){1,3}"
    r"(?:limb|limbs|arm|hand|forearm|leg|foot|fingers?|shoulder)"
    r"|(?:limb|limbs)\b)", re.I)


def clean(text):
    text = text.strip()
    # protect compounds where 'eye' is not an identity descriptor
    text = re.sub(r"\beye[-\s]level\b", "EYELEVEL", text, flags=re.I)
    # gendered pronouns -> singular they (gender must not leak into captions)
    text = IDENT_PRONOUNS.sub(
        lambda m: {"she": "they", "her": "their", "hers": "theirs",
                   "he": "they", "him": "them", "his": "their"}[m.group(0).lower()],
        text)
    # identity nouns -> neutral noun so sentences stay grammatical
    text = IDENT_NOUNS.sub("the person", text)
    text = re.sub(r"\b(the person)\s+(the person)\b", r"\1", text)
    # drop implant phrases whole, then identity-descriptive phrases; repair spacing/punctuation
    text = IDENT_IMPLANT.sub("", text)
    text = IDENT_PHRASES.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"EYELEVEL", "eye level", text, flags=re.I)
    return text.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="curated image folder")
    ap.add_argument("-o", "--output", required=True,
                    help="captioned folder (images + .txt sidecars)")
    ap.add_argument("--trigger", default="", help="trigger word for the captions")
    ap.add_argument("--run", default="", help="run folder to read the trigger from")
    ap.add_argument("--limit", type=int, default=0, help="caption only the first N images")
    ap.add_argument("--overwrite", action="store_true", help="re-caption existing sidecars")
    ap.add_argument("--model", default="", help="VL model override (default FP16 Qwen3-VL-4B)")
    args = ap.parse_args()

    trigger = args.trigger
    if not trigger and args.run:
        trigger = json.loads(
            (Path(args.run) / "run.json").read_text(encoding="utf-8")).get("trigger", "")
    if not trigger:
        raise SystemExit("no trigger word: pass --trigger or --run <run folder>")

    folder = Path(args.input)
    if not folder.is_dir():
        raise SystemExit(f"input folder not found: {folder}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if args.limit:
        imgs = imgs[:args.limit]
    todo = [p for p in imgs if args.overwrite or not (out / (p.stem + ".txt")).exists()]
    print(f"folder: {folder}\nimages: {len(imgs)}  to caption: {len(todo)}", flush=True)
    if not todo:
        return

    in_dir = comfy.INPUT_DIR / IN_DIR_SUB
    in_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for p in todo:
        shutil.copy2(p, in_dir / p.name)
        raw = comfy.vl_text(f"{IN_DIR_SUB}/{p.name}", INSTRUCTION, 220,
                            f"cap_{p.stem}", args.model)
        final = f"{trigger}, {clean(raw)}"
        (out / (p.stem + ".txt")).write_text(final, encoding="utf-8")
        shutil.copy2(p, out / p.name)
        done += 1
        print(f"   ok {p.stem}: {final[:110]}", flush=True)
    print(f"DONE: captioned {done} images into {out}", flush=True)


if __name__ == "__main__":
    main()