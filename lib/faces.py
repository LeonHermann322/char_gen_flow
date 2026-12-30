"""Face/body reference prep for char_gen_flow (character-agnostic).

Two derived references from a (high-res) portrait, both written into ComfyUI's
input dir under char_prep/:
  body_ref(ref, key)  -> <key>_body1024.png   longest side 1024 (pass-1 conditioning)
  face_ref(ref, key)  -> <key>_face1024.png   square face crop, GFPGAN-restored,
                          Lanczos to 1024x1024 (face-detail pass conditioning)
face_ref skips the GFPGAN job when <key>_face1024.png already exists and is not
older than the source image. Face detection uses insightface (buffalo_l).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib import comfy  # noqa: E402

PREP_SUB = "char_prep"
TARGET = 1024


def _face_box(path, margin=1.6):
    """Largest face in the image as a square, margin-padded, clamped box."""
    import cv2
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    img = cv2.imread(str(path))
    faces = app.get(img)  # FaceAnalysis public API: detect + landmark, bbox on each
    if not faces:
        raise SystemExit(f"no face detected in {path}")
    f = max(faces, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
    x0, y0, x1, y1 = (int(v) for v in f.bbox)
    side = int(max(x1 - x0, y1 - y0) * margin)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    H, W = img.shape[:2]
    x0 = max(0, min(cx - side // 2, W - side))
    y0 = max(0, min(cy - side // 2, H - side))
    return (x0, y0, x0 + side, y0 + side)


def body_ref(ref_path, key):
    """Full reference downscaled to 1024 on the longest side; returns input name."""
    from PIL import Image
    (comfy.INPUT_DIR / PREP_SUB).mkdir(parents=True, exist_ok=True)
    body = Image.open(ref_path).convert("RGB")
    scale = TARGET / max(body.size)
    if scale < 1:
        body = body.resize((round(body.width * scale), round(body.height * scale)),
                           Image.LANCZOS)
    body.save(comfy.INPUT_DIR / f"{PREP_SUB}/{key}_body1024.png")
    return f"{PREP_SUB}/{key}_body1024.png"


def face_ref(ref_path, key):
    """Face crop -> GFPGAN restore -> 1024x1024; returns input name."""
    from PIL import Image
    (comfy.INPUT_DIR / PREP_SUB).mkdir(parents=True, exist_ok=True)
    out = comfy.INPUT_DIR / f"{PREP_SUB}/{key}_face1024.png"
    src = Path(ref_path)
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return f"{PREP_SUB}/{key}_face1024.png"  # already restored, up to date
    box = _face_box(ref_path)
    crop_name = f"{PREP_SUB}/{key}_face_crop.png"
    Image.open(ref_path).convert("RGB").crop(box).save(comfy.INPUT_DIR / crop_name)
    api = {
        "1": {"class_type": "LoadImage", "inputs": {"image": crop_name, "upload": "image"}},
        "2": {"class_type": "GFPGANRestorer",
              "inputs": {"image": ["1", 0], "model_name": "GFPGANv1.4.pth"}},
        "3": {"class_type": "SaveImage",
              "inputs": {"images": ["2", 0], "filename_prefix": f"{PREP_SUB}/{key}_face_raw"}},
    }
    pid = comfy.post_retry("/prompt", {"prompt": api, "client_id": "char-prep"})["prompt_id"]
    comfy.wait({pid}, 900)
    outs = sorted((comfy.OUT_ROOT / PREP_SUB).glob(f"{key}_face_raw*.png"),
                  key=lambda p: p.stat().st_mtime)
    if not outs:
        raise SystemExit(f"GFPGAN restore produced no output for {key}")
    Image.open(outs[-1]).convert("RGB").resize((TARGET, TARGET), Image.LANCZOS).save(out)
    return f"{PREP_SUB}/{key}_face1024.png"


def prepare_refs(ref_path, key):
    """Both derived references: (body1024, face1024) input names."""
    return body_ref(ref_path, key), face_ref(ref_path, key)
