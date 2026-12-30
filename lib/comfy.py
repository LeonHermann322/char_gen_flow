"""Shared ComfyUI request, polling, and vision helpers."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = os.environ.get("COMFY_SERVER", "http://127.0.0.1:8188")
SHARED = Path(os.environ.get(
    "COMFY_SHARED", r"C:\Users\Leon\AppData\Local\Comfy-Desktop\ComfyUI-Shared"))
INPUT_DIR = SHARED / "input"
OUT_ROOT = SHARED / "output"
VL_MODEL = os.environ.get("COMFY_VL_MODEL", "Qwen3-VL-4B-Instruct")
CAP_SUB = "char_prep"                   # SaveText subfolder for VL outputs
# model files shared by every graph builder
UNET_NAME = "qwen_image_2.1_int8_convrot.safetensors"
VAE_NAME = "qwen_image_2.1_vae_bf16.safetensors"
CLIP_NAME = "qwen3vl_8b_w4a8.safetensors"
# These negatives target rendering artifacts, not identity traits; override with COMFY_NEGATIVE.
NEGATIVE = os.environ.get(
    "COMFY_NEGATIVE",
    "illustration, painting, anime, cartoon, CGI, 3D render, synthetic-looking skin, "
    "plastic-looking skin, airbrushed skin, heavy beauty retouching, stiff posed posture, "
    "formal posed portrait, artificial-looking lighting, blurry, low resolution, "
    "jpeg artifacts")


def rel_out(path, label="-o"):
    """Resolve a folder against ComfyUI's output dir; exits when outside it."""
    p = Path(path)
    try:
        rel = p.relative_to(OUT_ROOT) if p.is_absolute() else p
    except ValueError:
        raise SystemExit(f"{label} must point inside ComfyUI's output dir: {OUT_ROOT}") from None
    return rel.as_posix().strip("/")


def post(path, payload):
    req = urllib.request.Request(f"{SERVER}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def post_retry(path, payload, minutes=15):
    """POST that survives ComfyUI restarts (queueing fails while the server boots)."""
    t0 = time.time()
    while True:
        try:
            return post(path, payload)
        except Exception as ex:
            if time.time() - t0 > minutes * 60:
                raise
            print("   queue failed, server restarting? retrying in 30s:", str(ex)[:80], flush=True)
            time.sleep(30)


def wait(ids, timeout):
    """Poll /history until every prompt id finishes; raise on loss, failure, or timeout."""
    t0 = time.monotonic()
    warned = False
    failures = []
    while time.monotonic() - t0 < timeout:
        for pid in list(ids):
            try:
                h = json.loads(urllib.request.urlopen(f"{SERVER}/history/{pid}", timeout=20).read())
            except urllib.error.HTTPError as ex:
                if ex.code == 404:
                    failures.append(f"{pid}: history missing (possibly lost during restart)")
                    print("   LOST (history gone after restart)", pid[:8], flush=True)
                    ids.discard(pid)
                continue
            except Exception:
                if not warned:
                    print("   server unreachable, polling until it returns...", flush=True)
                    warned = True
                continue
            warned = False
            e = h.get(pid)
            if e:
                st = e.get("status", {}).get("status_str")
                files = [im["filename"] for o in e.get("outputs", {}).values()
                         for im in o.get("images", [])]
                if st != "success":
                    msgs = e.get("status", {}).get("messages", [])
                    err = next((m[1] for m in msgs
                                if isinstance(m, list) and m and m[0] == "execution_error"),
                               None)
                    if err:
                        detail = (f"node {err.get('node_id')} ({err.get('node_type')}): "
                                  f"{err.get('exception_message')}")
                    else:
                        detail = f"status={st!r}, messages={msgs[-2:]!r}"
                    failures.append(f"{pid}: {detail}")
                    print(f"   FAIL {pid[:8]} {detail}", flush=True)
                else:
                    print("   ok", pid[:8], len(files), "images", flush=True)
                ids.discard(pid)
        if not ids:
            if failures:
                raise RuntimeError("ComfyUI jobs did not all succeed: " + "; ".join(failures))
            return
        remaining = timeout - (time.monotonic() - t0)
        if remaining <= 0:
            break
        time.sleep(min(5, remaining))
    pending = ", ".join(sorted(ids))
    details = failures + [f"still pending: {pending}"]
    raise TimeoutError("Timed out waiting for ComfyUI jobs: " + "; ".join(details))


def vl_text(image, instruction, max_tokens, tag, model=None):
    """Run one AILab_QwenVL request using an image in ComfyUI's input folder."""
    api = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image, "upload": "image"}},
        "2": {"class_type": "AILab_QwenVL", "inputs": {
            "model_name": model or VL_MODEL, "quantization": "None (FP16)",
            "attention_mode": "auto", "preset_prompt": "\U0001f5bc\ufe0f Simple Description",
            "custom_prompt": instruction, "max_tokens": max_tokens,
            "keep_model_loaded": True, "seed": 1, "image": ["1", 0]}},
        "3": {"class_type": "SaveText", "inputs": {
            "text": ["2", 0], "filename_prefix": f"{CAP_SUB}/{tag}", "format": "txt"}},
    }
    pid = post_retry("/prompt", {"prompt": api, "client_id": "char-prep"})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 900:
        time.sleep(3)
        try:
            h = json.loads(urllib.request.urlopen(f"{SERVER}/history/{pid}", timeout=20).read())
        except urllib.error.HTTPError:
            raise SystemExit("ComfyUI restarted during VL call; rerun to resume.") from None
        except Exception:
            continue
        e = h.get(pid)
        if e:
            break
    else:
        raise SystemExit(f"TIMEOUT waiting for VL output {tag}")
    if e["status"]["status_str"] != "success":
        raise SystemExit(f"VL node failed for {tag}: {e['status'].get('messages', [])[:2]}")
    caps = sorted((OUT_ROOT / CAP_SUB).glob(f"{tag}*.txt"), key=lambda q: q.stat().st_mtime)
    if not caps:
        raise SystemExit(f"no text output saved for {tag}")
    return caps[-1].read_text(encoding="utf-8").strip()
