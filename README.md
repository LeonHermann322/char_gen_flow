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

Run-local metadata lives in `runs/<run_id>/` inside this repo, which is
gitignored: the reference copy, character caption, and blended scene prompts.
Generated sheets, captioned datasets, and LoRA outputs are stored in the folders
passed with `-o` (sheets are inside the ComfyUI output root).

## Setup

Requirements (verified on this machine, Windows, RTX 5080 16 GB):

1. **ComfyUI Desktop** with the Qwen-Image-2.1 stack:
   - UNET: `qwen_image_2.1_int8_convrot.safetensors`
   - VAE: `qwen_image_2.1_vae_bf16.safetensors`
   - CLIP: `qwen3vl_8b_w4a8.safetensors`
   - Server expected at `http://127.0.0.1:8188`
2. **Custom node `AILab_QwenVL`** with the vision model
   `Qwen3-VL-4B-Instruct` in **FP16**. Do not use the `-FP8` variant: it needs
   an untrusted hub kernel (`kernels-community/finegrained-fp8`) and fails to
   load on this machine.
3. **Python**: use the ComfyUI install's venv interpreter
   (`ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe`); the scripts
   use the Python standard library for the core chain, except for the optional
   face-detail pass dependencies listed below.
4. **ai-toolkit** checkout for step 5 (Qwen-Image LoRA training).
5. Paths to the ComfyUI shared folder (input/output) and server are read from
   the environment variables `COMFY_SHARED` and `COMFY_SERVER`, with defaults
   for this machine defined in `lib/comfy.py`. The VL model name is read from
   `COMFY_VL_MODEL` (default `Qwen3-VL-4B-Instruct`).

Step 3b additionally uses the optional ComfyUI custom nodes and models from
`Impact Pack` / `FaceDetailer` (including `face_yolov8m.pt`), plus Python
packages for the host interpreter: `Pillow`, `opencv-python`, and `insightface`.
The face pass is not part of the normal five-step LoRA chain.

## Step 1 — initialize a run

```
python steps/init_run.py -i path\to\vrn_ref.png --trigger "vrn character"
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

Each invocation captions the reference portrait through AILab_QwenVL with a detailed
description of visible, enduring identity traits (not clothing, accessories, pose, or
background), then blends that caption into every base scene prompt: stable traits are
preserved as described, including correct orientation for asymmetric features, while
garments and places come from the scene. The blender repeats every garment and place
named by the base scene verbatim. For scenes whose text names no place the blender
invents one concrete, tag-consistent
location, because an environment-less prompt inherits the reference photo's
background.

Writes a fresh `char_<key>_description.txt` and regenerates the selected entries in
`scene_prompts.json` on every invocation. `--limit N` blends only the first N scenes,
`--only <ids>` specific ones; `--model` overrides the vision model. The run folder is
audited at the end (`lib/audit.py` also works standalone:
`python lib/audit.py -i <run>`).

**Intimate and nude scenes.** An optional `scene_overrides.json` in the run folder
(`{"102": {"cloth": "nude"}}`) re-marks scenes per run without touching the base
library; steps 2 and 3 apply it, and step 2 regenerates scene prompts using the
overrides on each run. The cloth value `nude` appends the censorship-safe clause
"completely nude, bare skin with no clothing". Intimate scenes keep their own
wording: the vague "in intimate wear" fallback was removed, and the garment lexicon
matches whole words (lingerie included). Framing-specific coverage belongs in the
base scene text or run override rather than the fixed clothing clause.

## Step 3 — sheet generation

```
python steps/sheet_gen.py -i runs\vrn_20261216-185125 -o CharSheet_vrn
```

Queues the Qwen-Image-2.1 chain for every scene in the run's blended cache:
reference spliced into the text encoder, state clauses (head/gaze/expression/hair)
and the cloth-domain fallback appended at assembly time, grain 0.03, euler/simple,
cfg 2 by default with the negative conditioning connected to the sampler.
`--variants N` images per scene in one batch (default 4; curation keeps one keeper
per scene), `--chunk N` scenes per queue wave, `--only <ids>` for subsets,
`--cfg`/`--steps` overrides.

`-o` must resolve inside ComfyUI's output directory (SaveImage writes there); the
script prints the absolute folder. Queueing waits out temporary ComfyUI
unavailability. If a job fails, its history is lost during a restart, or the wait
times out, the step exits with an error instead of reporting success; rerun it after
resolving the underlying issue.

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

### Optional: face-detail pass (`steps/face_pass.py`)

```
python steps/face_pass.py -i runs\vrn_20261216-185125 --sheet-dir CharSheet_vrn --src Selected --ref-hi path\to\vrn_hi.png
```

This is a separate pass 3b for selected or generated sheet images. It extracts
a face reference from `--ref-hi`, queues Impact Pack `FaceDetailer` jobs, and
re-renders only detected faces using the full blended scene prompt and state
clause. Results go to `<sheet-dir>/FaceDetail` by default. `--out-sub`,
`--face-variants`, `--face-denoise`, `--face-guide`, `--chunk`, `--only`,
`--cfg`, and `--steps` override the defaults.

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
omitted. The VL instruction handles trait omission and neutral person
references without a banned-word cleaner; `clean()` only tidies spacing and
punctuation.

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
python steps/init_run.py     -i ref.png --trigger "vrn character"
python steps/scene_blend.py  -i runs\vrn_<stamp>
python steps/sheet_gen.py    -i runs\vrn_<stamp> -o CharSheet_vrn
::  curate one keeper per scene into a Selected folder
::  optional: python steps/face_pass.py -i runs\vrn_<stamp> --sheet-dir CharSheet_vrn --src Selected --ref-hi vrn_hi.png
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