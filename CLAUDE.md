# CLAUDE.md

Modular pipeline for training Qwen-Image-2.1 character LoRAs from a single
reference portrait. Six steps, each taking `-i` (input) and `-o` (output) so
steps can point at any folders. Full usage is in README.md; this file is the
agent-oriented summary.

## Layout

- `steps/` — pipeline scripts, each standalone (`init_run.py`, `scene_blend.py`,
  `sheet_gen.py`, `face_pass.py`, `caption.py`, `train_lora.py`).
- `lib/` — shared helpers, standard library only:
  - `comfy.py` — ComfyUI HTTP client, env defaults (`COMFY_SERVER`,
    `COMFY_SHARED`, `COMFY_VL_MODEL`, `COMFY_NEGATIVE`), restart-tolerant
    queueing/polling.
  - `prompts.py` — scene prompt assembly: state clauses, garment lexicon,
    `EMOTION_POOL`, `scene_overrides.json` handling, `HAIR_SAFE`.
  - `faces.py` — face/body reference prep (insightface crop + GFPGAN +
    Lanczos 1024), writes into ComfyUI input under `char_prep/`.
- `tests/` — contract tests (`python -m unittest discover -s tests`).
- `scenes/scene_library.json` — base scene library (list of scene dicts with
  `id`, `tags`, `scene`, `states`). **Never modified by any step**; character
  data only ever lands in the run folder.
- `runs/` — per-run working data (gitignored): reference copy, `run.json`,
  `char_<key>_description.txt`, `scene_prompts.json`, captions, datasets.

## Running

Use the ComfyUI install's venv interpreter (scripts need only the stdlib):
`ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe`.

Full chain:

```
python steps/init_run.py     -i ref.png --trigger "vrn woman"
python steps/scene_blend.py  -i runs\vrn_<stamp>
python steps/sheet_gen.py    -i runs\vrn_<stamp> -o CharSheet_vrn
::  curate one keeper per scene into the Selected subfolder of the sheet output
python steps/face_pass.py    -i runs\vrn_<stamp> --sheet-dir CharSheet_vrn --src Selected --ref-hi ref.png
python steps/caption.py      -i <sheet-dir>\FaceDetail -o Selected_capped --run runs\vrn_<stamp>
python steps/train_lora.py   -i Selected_capped -o lora_out --run runs\vrn_<stamp>
```

`face_pass.py` (step 4, required before captioning) re-denoises only faces via
Impact Pack FaceDetailer, conditioned on a high-res face reference plus the
scene's blended prompt; results land in the sheet folder's `FaceDetail`
subfolder. Source filenames must keep their `CharSheet_<sceneid>_` prefix.

## Invariants and gotchas

- **Captioning rule** (all characters): captions mention only what varies
  image to image (shot type, angle, pose, expression, gaze, head orientation,
  clothing, background, lighting). Everything inherent to the character binds
  to the trigger word and is omitted.
- **cfg must stay 2** (default) so the negative pass is active; cfg 1 lets
  reference outfits/backgrounds bleed into scenes.
- **Vision model**: `Qwen3-VL-4B-Instruct` in FP16. Never the `-FP8` variant —
  it needs an untrusted hub kernel and fails to load on this machine.
- **Nude scenes**: `scene_overrides.json` in the run folder
  (`{"102": {"cloth": "nude"}}`) re-marks scenes per run; `nude` appends the
  censorship-safe clause (side/back/covered angles only).
- **Expression pool**: step 3 replaces neutral/soft_smile library expressions
  with `EMOTION_POOL` entries deterministically by scene id, so the LoRA does
  not bake in the library's smile bias.
- **Resume-safe steps**: scene blending caches descriptions and prompts (reuse
  unless `--force`), captioning and the face pass skip existing outputs;
  re-running after interruption is expected.
- `-o` for sheet generation must resolve inside ComfyUI's output directory
  (SaveImage writes there); step 5 launches ai-toolkit through its own venv.
- ComfyUI is expected at `http://127.0.0.1:8188` with UNet
  `qwen_image_2.1_int8_convrot.safetensors` and VAE
  `qwen_image_2.1_vae_bf16.safetensors`.

## Code style

- Python 3.11+ (CI runs 3.11), standard library only in `lib/` and step
  scripts (heavy deps — cv2, insightface, GFPGAN, Pillow — are imported
  lazily inside functions; the face pass needs them in the host Python).
- Scripts are self-contained CLI entry points with `argparse`; shared logic
  goes in `lib/`.
- Verify changes with `ruff check .` and
  `python -m unittest discover -s tests` (CI: `.github/workflows/ci.yml`).