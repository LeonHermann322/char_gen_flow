# char_gen_flow

This repository contains a modular pipeline for training Qwen-Image-2.1 character
LoRAs from a single reference portrait. Each step is a separate command-line
script with configurable input and output folders.

## Visualization overview

```mermaid
flowchart TD
    A["Reference portrait"] --> B["1. Initialize run<br/>Save reference and run metadata"]
    B --> C["2. Blend scenes<br/>Describe identity and adapt scene prompts"]
    C --> D["3. Generate sheets<br/>Create image variants per scene"]
    D --> E["Review and curate<br/>Choose one keeper per scene"]
    E --> F["4. Refine faces<br/>Required; needs a high-res reference"]
    F --> G["5. Caption refined images<br/>Create training captions"]
    G --> H["6. Train LoRA<br/>Build and run the training config"]
    H --> I["Character LoRA weights"]
```

The documented workflow requires face refinement before captioning. The scripts
remain independently callable, so running them outside this sequence does not
enforce that requirement.

## Steps

1. **Initialize a run** — `steps/init_run.py` creates an isolated run folder
   with a copy of the reference portrait, run metadata, and the optional trigger
   word.
2. **Blend scenes** — `steps/scene_blend.py` describes enduring traits in the
   reference and blends them into the base scene prompts, saving results in the
   run folder without changing the scene library; cached descriptions and prompts
   are reused, and `--force` explicitly regenerates selected scene prompts.
3. **Generate and curate sheets** — `steps/sheet_gen.py` creates image variants
   for each blended scene; choose one keeper per scene and place them in a
   `Selected` subfolder inside the sheet output folder.
4. **Refine faces (required)** — Run `steps/face_pass.py` on the selected images
   with a high-resolution reference of the character; its results go to the
   sheet folder's `FaceDetail` subfolder, which is the input for step 5.
   ```sh
   python steps/face_pass.py -i runs\<run_id> --sheet-dir CharSheet_<key> --src Selected --ref-hi path\to\high_res_ref.png
   ```
   Keep the generated `CharSheet_<scene-id>_...png` filenames so the face pass
   can associate each image with its scene prompt.
5. **Caption refined images** — `steps/caption.py` copies the face-refined images
   into a training folder and creates a caption for each, describing image
   variation while leaving enduring character traits to the trigger word.
   ```sh
   python steps/caption.py -i path\to\ComfyUI\output\CharSheet_<key>\FaceDetail -o path\to\Selected_capped --run runs\<run_id>
   ```
6. **Train the LoRA** — `steps/train_lora.py` writes the Qwen-Image-2.1 training
   config, runs ai-toolkit, and copies the resulting LoRA weights to the output
   folder.

Run `python steps/<script>.py --help` for each step's inputs and options.

## Setup

Requirements (verified on Windows with an RTX 5080 16 GB):

1. **ComfyUI Desktop** with the Qwen-Image-2.1 stack:
   - UNET: `qwen_image_2.1_int8_convrot.safetensors`
   - VAE: `qwen_image_2.1_vae_bf16.safetensors`
   - CLIP: `qwen3vl_8b_w4a8.safetensors`
   - Server expected at `http://127.0.0.1:8188`
2. **Custom node `AILab_QwenVL`** with `Qwen3-VL-4B-Instruct` in **FP16**.
   Avoid the FP8 variant; it requires an untrusted hub kernel.
3. **Python**: use the ComfyUI install's virtual environment interpreter (for
   example, `ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe`). The
   core pipeline uses the standard library.
4. **ai-toolkit** checkout for LoRA training.
5. **ComfyUI paths and model settings**: `COMFY_SHARED` and `COMFY_SERVER`
   configure the shared folder and server; `COMFY_VL_MODEL` sets the vision
   model. Defaults are defined in `lib/comfy.py`.

Face refinement requires the Impact Pack / FaceDetailer nodes and model
(`face_yolov8m.pt`), plus `Pillow`, `opencv-python`, and `insightface` in the
host Python environment.

### Run checks locally

Create a virtual environment:

```sh
python -m venv .venv
```

Activate it (`.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on macOS/Linux), then run:

```sh
python -m pip install ruff
ruff check --isolated --select E4,E7,E9,F .
python -m unittest discover -s tests
```
