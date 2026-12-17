#!/usr/bin/env python3
"""Step 3 of char_gen_flow: generate the character sheet batch.

Queues the Qwen-Image-2.1 chain (CLIP/UNET/VAE loaders, reference splice into the
text encoder, sampler, grain) for every scene in the run's blended prompt cache and
writes the images into a folder inside ComfyUI's output directory.

-i/--input   run folder from step 2 (needs scene_prompts.json and run.json)
-o/--output  image folder inside ComfyUI's output dir (name or relative path;
             e.g. CharSheet_vrn or runs/vrn/images — must stay inside output/)
--variants N images per scene in one batch (default 4; curation keeps 1 per scene)
--chunk N    scenes queued per wave (default 5)
--only IDS   comma-separated scene ids to generate (default: all in the cache)
--cfg N      guidance (default 2: activates the negative pass; cfg 1 leaves it inert)
--steps N    sampling steps (default 25)

State clauses (head/gaze/expression/hair), an arm-position clause for scenes that
name no arms (--arm-pose / --vary-pose) and the cloth-domain fallback are appended
at assembly time so the reference portrait's defaults cannot bleed into generations.
Queueing is restart-tolerant: server restarts are waited out, lost jobs are logged.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import comfy  # noqa: E402
from lib.prompts import (ARM_POOL, ARMANY, CLOTH_CLAUSE, EMOTION_POOL, HAIR_SAFE,  # noqa: E402
                         RAISED, apply_overrides, arm_clause, clause, garment_tokens)


def scene_api(num, text, neg, variants, out_folder, ref, cfg, steps, seed_off=0):
    b = 10
    s1, s2 = 61000 + (num - 1) * 100 + seed_off, 62000 + (num - 1) * 100 + seed_off
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_8b_w4a8.safetensors", "type": "qwen_image", "device": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {
            "vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": ref, "upload": "image"}},
        str(b): {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["1", 0], "images.image_1": ["4", 0], "vae": ["3", 0],
            "prompt": text, "negative_prompt": neg, "resolution": 1024}},
        str(b + 1): {"class_type": "EmptyLatentImage",
                     "inputs": {"width": 1024, "height": 1024, "batch_size": variants}},
        str(b + 2): {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": [str(b), 0], "negative": [str(b), 0],
            "latent_image": [str(b + 1), 0], "seed": s1, "steps": steps, "cfg": cfg,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        str(b + 3): {"class_type": "VAEDecode", "inputs": {
            "samples": [str(b + 2), 0], "vae": ["3", 0]}},
        str(b + 4): {"class_type": "ImageAddNoise", "inputs": {
            "image": [str(b + 3), 0], "seed": s2, "strength": 0.03}},
        str(b + 5): {"class_type": "SaveImage", "inputs": {
            "images": [str(b + 4), 0],
            "filename_prefix": f"{out_folder}/CharSheet_{num:03d}"}},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="run folder from step 2")
    ap.add_argument("-o", "--output", required=True,
                    help="image folder inside ComfyUI's output dir")
    ap.add_argument("--variants", type=int, default=4,
                    help="images per scene in one batch (default 4)")
    ap.add_argument("--chunk", type=int, default=5, help="scenes queued per wave (default 5)")
    ap.add_argument("--only", default="", help="comma-separated scene ids")
    ap.add_argument("--cfg", type=float, default=2.0,
                    help="guidance; default 2 activates the negative pass")
    ap.add_argument("--steps", type=int, default=25, help="sampling steps (default 25)")
    ap.add_argument("--expressions", default="",
                    help="expression pool: 'pool' for the built-in list or a JSON file path")
    ap.add_argument("--expr-override", default="neutral,soft_smile",
                    help="comma-separated library expr values the pool replaces")
    ap.add_argument("--vary-expression", action="store_true",
                    help="one job per variant with a different pool expression "
                         "(multiplies job count by --variants)")
    ap.add_argument("--arm-pose", default="pool",
                    help="arm-position clause source for scenes naming no arms: "
                         "'pool', a JSON file path, or 'off'")
    ap.add_argument("--vary-pose", action="store_true",
                    help="one job per variant with a different arm clause "
                         "(multiplies job count by --variants)")
    args = ap.parse_args()

    run = Path(args.input)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    blend = {e["id"]: e for e in
             json.loads((run / "scene_prompts.json").read_text(encoding="utf-8"))}
    lib = {e["id"]: e for e in
           json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}
    lib = apply_overrides(lib, run)
    if not blend:
        raise SystemExit("run folder has no scene_prompts.json: run step 2 first")

    out = Path(args.output)
    try:
        out_rel = out.relative_to(comfy.OUT_ROOT) if out.is_absolute() else out
    except ValueError:
        raise SystemExit(f"-o must point inside ComfyUI's output dir: {comfy.OUT_ROOT}")
    out_rel = out_rel.as_posix().strip("/")

    ref = meta["reference"]
    if not (comfy.INPUT_DIR / ref).exists():
        raise SystemExit(f"reference {ref} missing from ComfyUI input: run step 2 first")

    if args.expressions in ("", "pool"):
        expr_pool = EMOTION_POOL
    else:
        expr_pool = [str(x) for x in
                     json.loads(Path(args.expressions).read_text(encoding="utf-8"))]
    override_set = {s.strip() for s in args.expr_override.split(",") if s.strip()}

    if args.arm_pose in ("", "pool"):
        arm_pool = ARM_POOL
    elif args.arm_pose == "off":
        arm_pool = []
    else:
        arm_pool = [str(x) for x in
                    json.loads(Path(args.arm_pose).read_text(encoding="utf-8"))]

    pool = sorted(blend)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        pool = [s for s in pool if str(s) in want]
    if not pool:
        raise SystemExit("no scenes selected")
    missing = sorted(set(lib) - set(blend))
    if missing:
        print(f"warning: cache incomplete, ids {missing} will be skipped", flush=True)

    total = len(pool) * args.variants
    print(f"images folder: {comfy.OUT_ROOT / out_rel}", flush=True)
    print(f"scenes: {len(pool)}   variants/scene: {args.variants}   => ~{total} images "
          f"(curation goal: 1 keeper per scene)", flush=True)

    done = 0
    arm_bleed = 0
    for start in range(0, len(pool), args.chunk):
        chunk = pool[start:start + args.chunk]
        ids = set()
        for num in chunk:
            st = lib[num]["states"]
            hair_ov = blend[num].get("hair_clause")
            if hair_ov is None:
                hair_ov = HAIR_SAFE.get(st.get("hair"), "")
            lib_expr = st.get("expr")
            expr_ov = (expr_pool[num % len(expr_pool)]
                       if expr_pool and lib_expr in override_set else None)
            if expr_ov is not None:
                print(f"scene {num}: library expression '{lib_expr}' -> pool entry", flush=True)
            # posture clause is a fallback: skip when the blended text already
            # states limbs, so enriched blends keep their own pose wording
            arm = (arm_clause(num, st, arm_pool)
                   if arm_pool and not ARMANY.search(lib[num]["scene"])
                   and not ARMANY.search(blend[num]["scene"]) else None)
            if arm and RAISED.search(blend[num]["scene"]):
                arm_bleed += 1
            vary_expr = args.vary_expression and expr_ov is not None
            vary_arm = args.vary_pose and arm is not None
            if not vary_expr and not vary_arm:
                jobs = [(0, args.variants, expr_ov, arm)]
            else:
                jobs = [(v, 1,
                         expr_pool[(num + v) % len(expr_pool)] if vary_expr else expr_ov,
                         arm_pool[(num + v) % len(arm_pool)] if vary_arm else arm)
                        for v in range(args.variants)]
            for off, batch, expr, ar in jobs:
                cl = clause(st, hair_ov, expr)
                prompt = blend[num]["scene"]
                if cl:
                    prompt += ", " + cl
                if ar:
                    prompt += ", " + ar
                if not garment_tokens(prompt) and st.get("cloth") in CLOTH_CLAUSE:
                    prompt += ", " + CLOTH_CLAUSE[st["cloth"]]
                r = comfy.post_retry("/prompt", {"prompt": scene_api(
                    num, prompt, comfy.NEGATIVE, batch, out_rel, ref,
                    args.cfg, args.steps, seed_off=off),
                    "client_id": f"sheet-gen-{num}-{off}"})
                ids.add(r["prompt_id"])
        print(f"queued scenes {chunk}: {len(ids)} job(s)", flush=True)
        comfy.wait(ids, 7200)
        done += len(chunk)
    if arm_bleed:
        print(f"note: {arm_bleed} scene(s) name no arms but the blend text carries "
              "raised/lifted wording - possible reference-photo bleed; the arm clause "
              "competes with it, curation decides", flush=True)
    print(f"DONE: {done} scenes in {comfy.OUT_ROOT / out_rel} (~{total} images)", flush=True)


if __name__ == "__main__":
    main()