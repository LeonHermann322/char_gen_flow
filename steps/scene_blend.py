#!/usr/bin/env python3
"""Step 2 of char_gen_flow: caption the reference and blend it into every base scene.

-i/--input   run folder from step 1 (or a bare reference image; then -o is required)
-o/--output  run folder to write char_<key>_description.txt and scene_prompts.json
             into (default: the run folder itself when -i is one)
--limit N    blend only the first N scenes (testing)
--model      vision model override (default: FP16 Qwen3-VL-4B-Instruct)

The base scene library (scenes/scene_library.json) is never modified: descriptions
and selected scene blends are regenerated on every invocation and written to the run
folder. The output cache is audited at the end with structural checks only (word cap,
unblended, template echo); content quality is judged by vision-based curation.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import audit, comfy  # noqa: E402
from lib.prompts import (CAPTION_INSTR, apply_overrides, blend_instruction,  # noqa: E402
                         char_key)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="run folder or reference image")
    ap.add_argument("-o", "--output", default="", help="run folder for caption + blends")
    ap.add_argument("--limit", type=int, default=0, help="blend only the first N scenes")
    ap.add_argument("--only", default="", help="comma-separated scene ids to blend")
    ap.add_argument("--model", default="", help="VL model override (default FP16 Qwen3-VL-4B)")
    args = ap.parse_args()

    src = Path(args.input)
    if src.is_dir():
        meta = json.loads((src / "run.json").read_text(encoding="utf-8"))
        key = meta["key"]
        ref_path = src / meta["reference"]
        out_dir = Path(args.output) if args.output else src
    else:
        if not args.output:
            raise SystemExit("-i is a bare reference image: pass -o <run folder>")
        key = char_key(src)
        ref_path = src
        out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ref_path.exists():
        raise SystemExit(f"reference image not found: {ref_path}")

    # the VL loads the reference through ComfyUI's input folder
    comfy.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ref_path, comfy.INPUT_DIR / ref_path.name)

    lib = {e["id"]: e for e in
           json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}
    lib = apply_overrides(lib, out_dir)

    desc_path = out_dir / f"char_{key}_description.txt"
    blend_path = out_dir / "scene_prompts.json"
    blend = {}
    if blend_path.exists():
        blend = {
            e["id"]: {"id": e["id"], "scene": e["scene"]}
            for e in json.loads(blend_path.read_text(encoding="utf-8"))
        }

    print("captioning reference portrait (one VL call)...", flush=True)
    desc_path.write_text(
        comfy.vl_text(ref_path.name, CAPTION_INSTR, 512, f"{key}_caption", args.model)
        + "\n", encoding="utf-8")
    desc = desc_path.read_text(encoding="utf-8").strip()

    ids = sorted(lib)
    if args.only:
        want_ids = {s.strip() for s in args.only.split(",") if s.strip()}
        ids = [i for i in ids if str(i) in want_ids]
    if args.limit:
        ids = ids[:args.limit]
    for n, sid in enumerate(ids, 1):
        txt = comfy.vl_text(ref_path.name,
                            blend_instruction(desc, lib[sid]["scene"],
                                              lib[sid].get("states") or {},
                                              lib[sid].get("tags")),
                            220, f"{key}_blend_{sid:03d}", args.model)
        blend[sid] = {"id": sid, "scene": txt}
        blend_path.write_text(json.dumps([blend[i] for i in sorted(blend)], indent=1),
                              encoding="utf-8")
        print(f"blended scene {sid} ({n}/{len(ids)})", flush=True)

    partial = len(blend) < len(lib)
    fails, warns = audit.audit(blend, lib,
                               ids=list(blend) if partial else None)
    scope = f"partial cache ({len(blend)}/{len(lib)})" if partial else "full cache"
    print(f"audit ({scope}): {len(fails)} fails, {len(warns)} warnings")
    for f in fails[:10]:
        print("   FAIL", f)
    for w in warns[:5]:
        print("   warn", w)
    print(f"run folder: {out_dir}  ->  pass it to step 3 with -i")


if __name__ == "__main__":
    main()