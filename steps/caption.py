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

Captioning rule (character-agnostic): the instruction explains the LoRA training goal
instead of listing banned words (2026-12-19 user decision): the model is told the
trigger word must carry every permanent trait and the caption every varying one, and
why (describing a permanent trait would teach the model that it varies). For a body
part carrying a permanent feature only its pose/contact may be captioned. clean()
therefore only tidies spacing and punctuation - trait omission and neutral phrasing
are carried entirely by the instruction, with no vocabulary nets by design; verify
with a leak audit of regenerated sidecars.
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
    "This photograph is one training image for a LoRA that represents a single person. "
    "The training goal: the trigger word alone must carry everything that identifies this "
    "person, so that any new image can be produced from the trigger word plus your "
    "caption. Split the photograph accordingly. Everything that would change from photo "
    "to photo for this person belongs in your caption: framing and camera angle, body "
    "pose and limb placement, facial expression, gaze and head orientation, clothing and "
    "accessories, setting and background, lighting - describe each concretely. Everything "
    "that is part of this person and would look the same in every photograph of them must "
    "stay out: facial structure, hair, skin and body, age, gender, ethnicity, and any "
    "permanent feature or device on the body (a device on a limb, a skin marking, a scar, "
    "differing eye colour, a piercing). Describing those would teach the model that they "
    "vary from image to image, which is exactly wrong - they belong to the trigger word. "
    "When a body part carries such a permanent feature, its pose still varies and must be "
    "captioned ('one hand braced on the railing', 'the other hand resting at their side'), "
    "but say nothing about the feature itself - its material, mechanism, construction, "
    "colour or appearance - because that is part of the person, not of this photograph. "
    "Never comment on these omissions or on your own caption. Refer to the person only as "
    "'the person' or 'the subject'; never use pronouns (she/her/he/his) or gendered nouns "
    "(woman/man). Every sentence must state something visible; no mood, atmosphere or "
    "composition commentary. Write 2-4 short prose sentences. No lists, no preamble, no "
    "markdown."
)

def clean(text):
    text = text.strip()
    # spacing/punctuation tidy-up only; every wording rule (trait omission, neutral
    # phrasing) lives in the instruction - no vocabulary nets by design (2026-12-19)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"\s+([,.])", r"\1", text)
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