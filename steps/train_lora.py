#!/usr/bin/env python3
"""Step 5 of char_gen_flow: train the character LoRA with ai-toolkit.

-i/--input   captioned folder from step 4 (images + .txt sidecars)
-o/--output  output folder: the generated config.yaml plus, after training,
             a copy of the final LoRA weights
--trigger    trigger word (used in the sample prompts and the default name);
             if omitted it is read from --run
--run        run folder (source of the trigger word via its run.json)
--name       config/run name (default: trigger slug + "_qwen_image_21_v1")
--steps      training steps (default 1500)
--rank       LoRA rank / alpha (default 32)
--kit        ai-toolkit checkout (default: AITK_KIT env or this machine's path)
--dry        write the config only, do not start training

The config mirrors the proven Qwen-Image-2.1 LoRA recipe: int8-quantized UNet
with qfloat8 text encoder, bf16 training, adamw8bit at lr 1e-4, flowmatch,
multi-resolution bucketing 512/768/1024, cached latents and text embeddings,
periodic saves and samples. Training runs through the ai-toolkit checkout's own
venv; console output streams live.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import comfy  # noqa: E402

CONFIG_TMPL = """job: extension
config:
  name: {name}
  process:
  - type: sd_trainer
    training_folder: output
    device: cuda:0
    network:
      type: lora
      linear: {rank}
      linear_alpha: {rank}
    save:
      dtype: float16
      save_every: 250
      max_step_saves_to_keep: 4
    datasets:
    - folder_path: {dataset}
      caption_ext: txt
      caption_dropout_rate: 0.05
      shuffle_tokens: false
      cache_latents_to_disk: true
      resolution:
      - 512
      - 768
      - 1024
    train:
      batch_size: 1
      cache_text_embeddings: true
      steps: {steps}
      gradient_accumulation: 1
      train_unet: true
      train_text_encoder: false
      gradient_checkpointing: true
      noise_scheduler: flowmatch
      optimizer: adamw8bit
      lr: 0.0001
      dtype: bf16
    model:
      name_or_path: {model}
      arch: qwen_image_2
      quantize: true
      qtype: int8
      quantize_te: true
      qtype_te: qfloat8
      low_vram: true
    sample:
      sampler: flowmatch
      sample_every: 250
      sample_start_step: 0
      width: 1024
      height: 1024
      prompts:
      - {trigger}, close-up portrait, soft window light, neutral thoughtful expression
      - {trigger}, waist-up shot, standing confidently outdoors at dusk
      - {trigger}, full-body shot, walking through a city street, candid photo
      - {trigger}, warm smile in a cozy cafe, waist-up, warm ambient light
      neg: ''
      seed: 42
      walk_seed: true
      guidance_scale: 1
      sample_steps: 25
meta:
  name: {name}
  version: '1.0'
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="captioned folder (images + .txt)")
    ap.add_argument("-o", "--output", required=True, help="output folder (config + weights)")
    ap.add_argument("--trigger", default="", help="trigger word")
    ap.add_argument("--run", default="", help="run folder to read the trigger from")
    ap.add_argument("--name", default="", help="config/run name")
    ap.add_argument("--steps", type=int, default=1500, help="training steps (default 1500)")
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank/alpha (default 32)")
    ap.add_argument("--kit", default=os.environ.get(
        "AITK_KIT", r"C:\Users\Leon\Documents\Strata\Workspace\comfy-setup\aitoolkit"),
        help="ai-toolkit checkout (default: AITK_KIT env)")
    ap.add_argument("--dry", action="store_true", help="write the config only")
    args = ap.parse_args()

    trigger = args.trigger
    if not trigger and args.run:
        trigger = json_trigger(Path(args.run))
    if not trigger:
        raise SystemExit("no trigger word: pass --trigger or --run <run folder>")

    src = Path(args.input)
    if not src.is_dir():
        raise SystemExit(f"captioned folder not found: {src}")
    n_imgs = sum(1 for p in src.iterdir()
                 if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    n_caps = sum(1 for p in src.iterdir() if p.suffix.lower() == ".txt")
    if not n_imgs or n_caps < n_imgs:
        raise SystemExit(f"{src}: {n_imgs} images but only {n_caps} captions: run step 4 first")

    name = args.name or f"{trigger.replace(' ', '_')}_qwen_image_21_v1"
    model = comfy.SHARED / "models" / "diffusion_models" / "qwen_image_2.1_int8_convrot.safetensors"
    if not model.exists():
        raise SystemExit(f"base model not found: {model}")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.yaml"
    cfg_path.write_text(CONFIG_TMPL.format(
        name=name, rank=args.rank, dataset=str(src.resolve()).replace("\\", "/"),
        steps=args.steps, model=str(model).replace("\\", "/"), trigger=trigger),
        encoding="utf-8")
    print(f"config: {cfg_path}")
    print(f"name: {name}   steps: {args.steps}   rank: {args.rank}   dataset: {src}")
    if args.dry:
        return

    kit = Path(args.kit)
    venv_py = kit / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        raise SystemExit(f"ai-toolkit venv not found: {venv_py} (pass --kit)")
    print(f"starting training via {venv_py} ...", flush=True)
    subprocess.run([str(venv_py), "run.py", str(cfg_path)], cwd=kit, check=False)

    final = kit / "output" / name / f"{name}.safetensors"
    if final.exists():
        dst = out / final.name
        shutil.copy2(final, dst)
        print(f"weights: {dst}")
    else:
        print(f"WARNING: final weights not found under {kit / 'output' / name}", flush=True)


def json_trigger(run_dir: Path) -> str:
    import json
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("trigger", "")


if __name__ == "__main__":
    main()