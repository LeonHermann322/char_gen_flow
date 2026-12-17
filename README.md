# char_gen_flow

Modular pipeline for training Qwen-Image-2.1 character LoRAs from a single
reference portrait. Five independent steps, each with `-i` (input) and `-o`
(output) so you can point every step at whichever folders you like.

| # | Step | Script | Input (`-i`) | Output (`-o`) |
|---|------|--------|--------------|---------------|
| 1 | Initialize run | `steps/init_run.py` | reference portrait | run folder under the runs root |
| 2 | Scene blending | `steps/scene_blend.py` | reference portrait / run folder | run folder (caption + blended prompts) |
| 3 | Sheet generation | `steps/sheet_gen.py` | run folder | image folder (batch per scene) |
| 4 | Image captioning | `steps/caption.py` | curated image folder | captioned folder (images + .txt) |
| 5 | LoRA training | `steps/train_lora.py` | captioned folder | LoRA output folder |

Everything intermediate lives in `runs/<run_id>/` inside this repo, which is
gitignored: reference copy, character caption, blended scene prompts, sheet
images, captions.

## Setup

Requirements (verified on this machine, Windows, RTX 5080 16 GB):

1. **ComfyUI Desktop** with the Qwen-Image-2.1 stack:
   - UNET: `qwen_image_2.1_int8_convrot.safetensors`
   - VAE: `qwen_image_2.1_vae_bf16.safetensors`
   - The stock workflow `Qwen Image 2.1 - Single Image` (text encoder included)
   - Server expected at `http://127.0.0.1:8188`
2. **Custom node `AILab_QwenVL`** with the vision model
   `Qwen3-VL-4B-Instruct` in **FP16**. Do not use the `-FP8` variant: it needs
   an untrusted hub kernel (`kernels-community/finegrained-fp8`) and fails to
   load on this machine.
3. **Python**: use the ComfyUI install's venv interpreter
   (`ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe`); the scripts
   only need the standard library.
4. **ai-toolkit** checkout for step 5 (Qwen-Image LoRA training).
5. Paths to the ComfyUI shared folder (input/output) and server are read from
   the environment variables `COMFY_SHARED` and `COMFY_SERVER`, with defaults
   for this machine defined in `lib/comfy.py`.

## Step 1 — initialize a run

```
python steps/init_run.py -i path\to\vrn_ref.png --trigger "vrn woman"
```

Creates `runs/<key>_<timestamp>/` containing a copy of the reference and a
`run.json` (run id, character key, trigger). The script prints the folder;
pass it to the next step with `-i`. The character key is the reference stem
minus a trailing `_ref` (`vrn_ref.png` → `vrn`); nothing character-specific is
stored in code.

## Step 2 — scene blending

```
python steps/scene_blend.py -i runs\vrn_20261216-185125
python steps/scene_blend.py -i path\to\vrn_ref.png -o runs\vrn_20261216-185125
```

Captions the reference portrait once through AILab_QwenVL (character traits only —
no clothing), then blends that caption into every base scene prompt: implants with
their mirror-corrected side, hair exactly as captioned, one facial marker in face
framings, every garment and place named by the base scene repeated verbatim. For
scenes whose text names no place the blender invents one concrete, tag-consistent
location, because an environment-less prompt inherits the reference photo's
background. Garment/environment drops trigger one retry per scene.

Writes into the run folder: `char_<key>_description.txt` and `scene_prompts.json`
(resumable if interrupted). `--limit N` blends only the first N scenes, `--only <ids>`
specific ones; `--model` overrides the vision model. The run folder is audited at
the end (`lib/audit.py` also works standalone: `python lib/audit.py -i <run>`).

**Intimate and nude scenes.** An optional `scene_overrides.json` in the run folder
(`{"102": {"cloth": "nude"}}`) re-marks scenes per run without touching the base
library; steps 2 and 3 apply it, and cached blends for scenes whose cloth state
changed are redone. The cloth value `nude` appends the censorship-safe clause
"completely nude, body angled away from the camera or covered by sheets, steam or
shadow, no explicit frontal view" — Qwen-Image-2.1 renders intimate/nude bodies but
sanitizes explicit frontal views, so nude keepers are side/back/covered angles,
while lingerie and underwear scenes may be front-facing. Intimate scenes keep their
own wording: the vague "in intimate wear" fallback that contradicted "implied
nudity" and let the reference outfit bleed in was removed, and the garment lexicon
now matches whole words (lingerie included). The audit fails nude prompts that
carry garment wording or lack nudity wording.

## Step 3 — sheet generation

```
python steps/sheet_gen.py -i runs\vrn_20261216-185125 -o CharSheet_vrn
```

Queues the Qwen-Image-2.1 chain for every scene in the run's blended cache:
reference spliced into the text encoder, state clauses (head/gaze/expression/hair)
and the cloth-domain fallback appended at assembly time, grain 0.03, euler/simple,
cfg 2 by default so the negative pass is active. `--variants N` images per scene in
one batch (default 4; curation keeps one keeper per scene), `--chunk N` scenes per
queue wave, `--only <ids>` for subsets, `--cfg`/`--steps` overrides.

`-o` must resolve inside ComfyUI's output directory (SaveImage writes there); the
script prints the absolute folder. Queueing waits out ComfyUI restarts and logs
prompts lost to them, so a full 125-scene run (~2–3 h) can be left alone.

**Expression pool.** The base library's expression axis is biased (37% neutral or
soft smile) and Qwen adds smiles of its own, which would bake that bias into the
LoRA. By default step 3 replaces the library expression of scenes whose `expr` is
`neutral` or `soft_smile` with entries from a character-neutral emotive pool
(`EMOTION_POOL` in `lib/prompts.py`), deterministically by scene id. `--expressions
<file.json>` swaps in your own pool; `--expr-override` changes which library values
get replaced. Scenes with a distinctive library expression keep it. `--vary-expression`
gives every variant of a scene its own pool expression (one job per variant — job
count multiplies by `--variants`). Expressions are captioned as variable attributes,
so they diversify the training signal instead of binding to the trigger word.

## Step 4 — image captioning

```
python steps/caption.py -i path\to\Selected -o path\to\Selected_capped --run runs\vrn_20261216-185125
```

Captures the keepers you picked from a sheet run into a self-contained training
folder: every image copied next to its trigger-prefixed `.txt` sidecar. The
caption rule is character-agnostic — captions mention only what varies image to
image (shot type, angle, pose, expression, gaze, head orientation, clothing,
background, lighting); everything inherent to the person (face, hair, skin,
build, permanent body features or devices) binds to the trigger word and is
omitted. A cleaner net strips gendered pronouns/nouns and identity or implant
vocabulary the VL may still leak.

`--trigger` sets the word directly, or `--run` reads it from the run's
`run.json`. Existing sidecars are skipped (resume-safe); `--overwrite` redoes
them, `--limit N` captions only the first N images, `--model` overrides the
vision model.

## Step 5 — LoRA training

```
python steps/train_lora.py -i path\to\Selected_capped -o lora_out --run runs\vrn_20261216-185125
```

Writes the Qwen-Image-2.1 LoRA config (int8 UNet + qfloat8 text encoder, bf16,
adamw8bit lr 1e-4, flowmatch, 512/768/1024 buckets, cached latents and text
embeddings, periodic saves and samples) and starts ai-toolkit through its own
venv; console output streams live. `--dry` writes the config without training,
`--name`/`--steps`/`--rank`/`--kit` override the defaults. After training the
final `<name>.safetensors` is copied into the output folder next to the config.

## Full chain

```
python steps/init_run.py     -i ref.png --trigger "vrn woman"
python steps/scene_blend.py  -i runs\vrn_<stamp>
python steps/sheet_gen.py    -i runs\vrn_<stamp> -o CharSheet_vrn
::  curate one keeper per scene into a Selected folder
python steps/caption.py      -i Selected -o Selected_capped --run runs\vrn_<stamp>
python steps/train_lora.py   -i Selected_capped -o lora_out --run runs\vrn_<stamp>
```

## Conventions

- Captioning rule (all characters): captions describe only what varies image to
  image — shot type, angle, pose, expression, gaze, head orientation, clothing,
  background, lighting. Everything inherent to the character (face, hair, skin,
  build, permanent body features or devices) binds to the trigger word and is
  omitted from captions.
- The base scene library (`scenes/scene_library.json`) is never modified by any
  step; character data only ever lands in the run folder.
- Generation runs at cfg 2 so the negative pass is active; cfg 1 leaves
  negatives inert and reference outfits/backgrounds bleed into scenes.