#!/usr/bin/env python3
"""Step 4 of char_gen_flow: required face-detail pass over selected sheet images.

Re-denoises only the face of selected CharSheet images (Impact Pack FaceDetailer),
conditioned on BOTH the high-detail face reference extracted from --ref-hi
(insightface square crop -> GFPGAN restore -> 1024x1024) AND the scene's full
blended prompt plus state clause, so expression/gaze/pose cues reach the re-render.

Sources live in <sheet-dir>/<src> (default: <sheet-dir> itself, e.g. a "Selected"
curation folder; filenames must keep their CharSheet_<sceneid>_ prefix). Results go
to <sheet-dir>/<out-sub> (default FaceDetail); existing outputs are skipped (resume).
--face-variants N queues N seeds per source image, saved as <stem>_v<k>.png.

-i/--input         run folder from step 2 (needs scene_prompts.json and run.json)
--sheet-dir        folder inside ComfyUI's output dir that anchors src/out (e.g. CharSheet_4)
--src              subfolder of --sheet-dir holding the source images (default: none)
--out-sub          subfolder of --sheet-dir for results (default: FaceDetail)
--ref-hi           high-res reference image the face is extracted from
--face-variants N  re-renders per source image, different seeds (default 1)
--face-denoise     FaceDetailer denoise strength (default 0.4)
--face-guide       FaceDetailer crop guide size (default 1024)
--chunk            images queued per wave (default 20)
--only IDS         comma-separated scene ids to process (default: all in the cache)
--cfg N            guidance (default 2)
--steps N          sampling steps (default 25)

The FaceDetailer graph mirrors sheet_gen's proven pass-1 chain (same loaders, same
TextEncodeQwenImage21 with the face reference on the images.image_1 autogrow slot).
Queueing is restart-tolerant via lib/comfy.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import comfy, faces  # noqa: E402
from lib.prompts import HAIR_SAFE, apply_overrides, clause  # noqa: E402


def face_api(in_name, face_ref, prompt, out_prefix, seed, args):
    """FaceDetailer graph: re-denoise only the face of one generated image."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": in_name, "upload": "image"}},
        "2": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_8b_w4a8.safetensors", "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": face_ref, "upload": "image"}},
        "6": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["3", 0], "images.image_1": ["5", 0], "vae": ["4", 0],
            "prompt": prompt, "negative_prompt": comfy.NEGATIVE, "resolution": 1024}},
        "7": {"class_type": "UltralyticsDetectorProvider",
              "inputs": {"model_name": "bbox/face_yolov8m.pt"}},
        "8": {"class_type": "FaceDetailer", "inputs": {
            "image": ["1", 0], "model": ["2", 0], "clip": ["3", 0], "vae": ["4", 0],
            "positive": ["6", 0], "negative": ["6", 1], "bbox_detector": ["7", 0],
            "guide_size": args.face_guide, "guide_size_for": False, "max_size": 1024,
            "seed": seed, "steps": args.steps, "cfg": args.cfg,
            "sampler_name": "euler", "scheduler": "simple",
            "denoise": args.face_denoise, "feather": 48, "noise_mask": True,
            "force_inpaint": False, "bbox_threshold": 0.5, "bbox_dilation": 10,
            "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1",
            "sam_dilation": 0, "sam_threshold": 0.5, "sam_bbox_expansion": 0,
            "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False",
            "drop_size": 10, "wildcard": "", "cycle": 1}},
        "9": {"class_type": "SaveImage", "inputs": {
            "images": ["8", 0], "filename_prefix": out_prefix}},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="run folder from step 2")
    ap.add_argument("--sheet-dir", required=True,
                    help="folder inside ComfyUI's output dir anchoring src/out")
    ap.add_argument("--src", default="",
                    help="subfolder of --sheet-dir holding the source images")
    ap.add_argument("--out-sub", default="FaceDetail",
                    help="subfolder of --sheet-dir for results (default FaceDetail)")
    ap.add_argument("--ref-hi", required=True, help="high-res reference image")
    ap.add_argument("--face-variants", type=int, default=1,
                    help="re-renders per source image, different seeds (default 1)")
    ap.add_argument("--face-denoise", type=float, default=0.4,
                    help="FaceDetailer denoise strength (default 0.4)")
    ap.add_argument("--face-guide", type=int, default=1024,
                    help="FaceDetailer crop guide size (default 1024)")
    ap.add_argument("--chunk", type=int, default=20, help="images queued per wave (default 20)")
    ap.add_argument("--only", default="", help="comma-separated scene ids")
    ap.add_argument("--cfg", type=float, default=2.0, help="guidance (default 2)")
    ap.add_argument("--steps", type=int, default=25, help="sampling steps (default 25)")
    args = ap.parse_args()

    run = Path(args.input)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    blend = {e["id"]: e for e in
             json.loads((run / "scene_prompts.json").read_text(encoding="utf-8"))}
    lib = {e["id"]: e for e in
           json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}
    lib = apply_overrides(lib, run)

    sheet = Path(args.sheet_dir)
    try:
        sheet_rel = sheet.relative_to(comfy.OUT_ROOT) if sheet.is_absolute() else sheet
    except ValueError:
        raise SystemExit(f"--sheet-dir must point inside ComfyUI's output dir: {comfy.OUT_ROOT}")
    sheet_rel = sheet_rel.as_posix().strip("/")

    src_rel = sheet_rel
    if args.src.strip("/"):
        src_rel = f"{sheet_rel}/{args.src.strip('/')}"
    src_dir = comfy.OUT_ROOT / src_rel
    if not src_dir.is_dir():
        raise SystemExit(f"source folder not found: {src_dir}")
    out_sub = args.out_sub.strip("/") or "FaceDetail"
    out_dir = comfy.OUT_ROOT / sheet_rel / out_sub
    out_dir.mkdir(parents=True, exist_ok=True)

    hi = Path(args.ref_hi)
    if not hi.exists():
        raise SystemExit(f"--ref-hi not found: {hi}")
    face_ref = faces.face_ref(hi, meta["key"])
    print(f"face reference ready: {face_ref}", flush=True)
    print(f"sources: {src_dir}   results: {out_dir}   variants/image: {args.face_variants}",
          flush=True)

    ids_all = sorted(blend)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        ids_all = [s for s in ids_all if str(s) in want]
    if not ids_all:
        raise SystemExit("no scenes selected")

    (comfy.INPUT_DIR / "face_pass").mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    for start in range(0, len(ids_all), args.chunk):
        chunk = ids_all[start:start + args.chunk]
        fids = set()
        for num in chunk:
            st = lib[num]["states"]
            hair_ov = blend[num].get("hair_clause")
            if hair_ov is None:
                hair_ov = HAIR_SAFE.get(st.get("hair"), "")
            prompt = blend[num]["scene"]
            cl = clause(st, hair_ov)
            if cl:
                prompt += ", " + cl
            for src in sorted(src_dir.glob(f"CharSheet_{num:03d}_*.png")):
                stem = src.stem
                in_name = f"face_pass/{stem}.png"
                shutil.copy2(src, comfy.INPUT_DIR / in_name)
                for k in range(args.face_variants):
                    out_name = stem if args.face_variants == 1 else f"{stem}_v{k}"
                    if (out_dir / (out_name + ".png")).exists():
                        skipped += 1
                        continue
                    r = comfy.post_retry("/prompt", {"prompt": face_api(
                        in_name, face_ref, prompt, f"{sheet_rel}/{out_sub}/{out_name}",
                        1234 + num * 10 + k, args),
                        "client_id": f"face-{num}-{stem}-{k}"})
                    fids.add(r["prompt_id"])
                    done += 1
        if fids:
            print(f"face detail pass: {len(fids)} job(s)", flush=True)
            comfy.wait(fids, 7200)
    print(f"DONE: {done} face-detail image(s) in {out_dir} ({skipped} already present)",
          flush=True)


if __name__ == "__main__":
    main()