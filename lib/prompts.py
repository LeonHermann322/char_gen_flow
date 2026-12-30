"""Character-neutral prompt building blocks for char_gen_flow.

Everything here is language-level vocabulary and clause maps: nothing
character-specific. Character data lives only in run folders (caption text and
blended prompts), never in code.
"""
import json
import re
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def norm(t):
    """Accent-folded lowercase text for vocabulary checks (café == cafe)."""
    return unicodedata.normalize("NFKD", t.lower()).encode("ascii", "ignore").decode()

# hair-state clauses that make no claim about hair type/colour, so blended runs
# stay correct for any character (voluminous/hidden get no generic clause)
HAIR_SAFE = {"wind": "hair blown loose by wind",
             "wet": "damp hair clinging to the temples",
             "pulled": "hair swept back behind the ears",
             "covered": "hair hidden under hood or scarf",
             "motion": "hair swinging with the movement"}

# generic garment/material vocabulary: verifies that a blend preserved the scene's
# clothing wording (character-neutral, language-level)
GARMENTS = ("sweater", "cardigan", "jacket", "coat", "shirt", "blouse", "t-shirt", "tee",
            "dress", "skirt", "jeans", "trousers", "pants", "shorts", "leggings", "hoodie",
            "sweatshirt", "vest", "blazer", "suit", "gloves", "scarf", "hat", "beanie",
            "cap", "boots", "sneakers", "shoes", "apron", "overalls", "jumpsuit",
            "swimsuit", "robe", "parka", "anorak", "windbreaker", "tights", "sundress",
            "slip", "turtleneck", "rain shell", "velvet", "satin", "linen", "denim",
            "leather", "wool", "cashmere", "flannel", "quilted", "puffer", "top", "gown",
            "raincoat", "pajamas", "smock", "underwear", "lingerie", "joggers", "chinos")


def garment_tokens(text):
    """Whole-word garment matches ("slipping" must not match "slip")."""
    t = text.lower()
    return [g for g in GARMENTS if re.search(r"\b" + re.escape(g) + r"\b", t)]


# fallback clothing clause per cloth-domain state tag, appended at prompt assembly when
# a scene text names no garment at all (character-neutral, language-level).
# "intimate" is deliberately absent: intimate scenes carry their own wording (lingerie,
# underwear, bare shoulders, implied nudity) and a vague fallback contradicted it, which
# let the reference photo's outfit bleed in. "nude" stays plain ("completely nude, bare
# skin") because framing-specific angle/cover guidance belongs in per-scene overlay
# text: a fixed clause contradicted non-back framings. The model renders nude bodies
# but sanitizes explicit frontal views, so front-facing nude scenes are a curation risk.
CLOTH_CLAUSE = {"casual": "dressed in simple casual everyday clothes",
                "outerwear": "wearing a warm coat or jacket over simple clothes",
                "athletic": "dressed in athletic wear",
                "seasonal": "dressed in season-appropriate clothes",
                "work": "dressed in practical work clothes",
                "formal": "dressed in smart formal clothes",
                "nude": "completely nude, bare skin with no clothing"}

def apply_overrides(lib, run_dir):
    """Merge a run's optional scene_overrides.json ({id: {"cloth"|"scene"}}) into the
    library copy, so per-character runs can re-mark scenes (e.g. cloth=nude) without
    ever editing scenes/scene_library.json."""
    p = Path(run_dir) / "scene_overrides.json"
    if not p.exists():
        return lib
    for sid, o in json.loads(p.read_text(encoding="utf-8")).items():
        e = lib.get(int(sid))
        if e is None:
            continue
        if "cloth" in o:
            e["states"]["cloth"] = o["cloth"]
        if "scene" in o:
            e["scene"] = o["scene"]
    return lib


def parse_ids(text):
    """Comma-separated scene ids -> set of stripped strings (empty for "")."""
    return {s.strip() for s in text.split(",") if s.strip()}


def load_library():
    """The base scene library as {id: entry}. Never modified in place."""
    return {e["id"]: e for e in
            json.loads((REPO / "scenes" / "scene_library.json").read_text(encoding="utf-8"))}


def load_run(run_dir):
    """(meta, blend, lib) for a step-2 run folder, overrides already applied."""
    run = Path(run_dir)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    blend = {e["id"]: e for e in
             json.loads((run / "scene_prompts.json").read_text(encoding="utf-8"))}
    return meta, blend, apply_overrides(load_library(), run)


def hair_clause(entry, st):
    """The blend's cached hair clause, or the generic HAIR_SAFE fallback."""
    ov = entry.get("hair_clause")
    return HAIR_SAFE.get(st.get("hair"), "") if ov is None else ov


def char_key(ref) -> str:
    """Character key from a reference filename: vrn_ref.png -> vrn."""
    stem = Path(ref).stem if not isinstance(ref, str) else ref
    return stem[:-4] if stem.endswith("_ref") else stem


CAPTION_INSTR = (
    "Describe this photograph objectively, to keep one character consistent across "
    "generated images. Cover, in flowing prose: face structure and skin (shape, eyes, "
    "eyebrows, nose, mouth, moles or marks, skin tone and texture), hair (colour, length, "
    "style), build, and any prosthetic or implant (which side of the body it is on, its "
    "materials, joints and cables). For any implant or prosthetic, state the side as the "
    "person's own left or right, mirror-corrected: if it appears on the viewer's left "
    "while she faces the camera, that is her right. Do NOT describe clothing, "
    "accessories, jewellery or worn items: outfits change from scene to scene and must "
    "never be implied. 120-180 words. No preamble, no markdown, no lists.")


# bump when blend_instruction changes; scene_blend treats entries stamped with an
# older version as stale and re-blends them
BLEND_INSTR_VERSION = 5


def blend_instruction(desc, scene, st, tags=None):
    tag_txt = (" SCENE TAGS: " + ", ".join(tags)) if tags else ""
    return (
        "You are writing the prompt for an image model that will also receive a reference "
        "portrait of this person. The portrait supplies identity; your prompt supplies "
        "everything about this one photograph - the person placed in the BASE SCENE below - "
        "so the result reads as a single new photograph of this exact person. "
        f"CHARACTER, described from the reference portrait: {desc} "
        f"BASE SCENE to place them in: {scene} "
        f"SCENE STATES: head={st.get('head')}, gaze={st.get('gaze')}, expression={st.get('expr')}, "
        f"framing={st.get('framing')}, pose={st.get('pose')}, light={st.get('light')}, "
        f"hair={st.get('hair')}, clothing={st.get('cloth')}." + tag_txt + " "
        "Write ONE natural-language paragraph, at most 140 words, of this scene with this "
        "person in it. "
        "Identity: every permanent trait the CHARACTER text establishes - face, hair, body, "
        "and any marking or device on the body - must appear exactly as that text describes "
        "it, never contradicted, and nothing beyond it may be invented; where the text "
        "establishes no marking or device, the person's body is entirely organic and none "
        "may be added. A body part carrying a permanent feature is shown carrying it in "
        "this image too, in exactly the form the text establishes - when clothing covers "
        "it, only the portion that stays visible - while the rest of the body stays as the "
        "text establishes it, so the person reads unmistakably as themselves. "
        "Pose: the scene decides the pose, never the portrait - the portrait's own pose "
        "must not leak into the image. When the framing shows the body, state the full "
        "body configuration in concrete physical terms: what supports the person's weight, "
        "the torso orientation, and where each visible arm and hand is and what it touches "
        "or holds, so someone who cannot see the image could reconstruct every limb "
        "position; for dynamic actions also state what they are planted on and which limb "
        "leads, so the anatomy stays coherent. Choose a configuration that fits the "
        "activity rather than a neutral default standing pose. When the framing is a "
        "close-up or bust shot, describe only the facial fragment and any garment visible "
        "in frame - never re-stage a close-up as a full-body scene. "
        "Clothing, accessories and setting come only from the BASE SCENE: repeat every "
        "garment it names in the same wording, enrich each with one concrete detail "
        "consistent with the scene and its weather or activity (fabric texture, fit, how "
        "it is worn). Where the clothing state is intimate or nude, keep the scene's own "
        "wording and describe only what is present. Otherwise the image model fills every "
        "body region the prompt leaves unstated from the reference portrait, so state "
        "clothing for every region the frame shows: the scene's garment where it names "
        "one, and where it names none for a visible region, one garment consistent with "
        "the scene's setting and the stated clothing state - never the portrait's outfit, "
        "which must appear nowhere in the image. Keep every place the scene names "
        "verbatim; when it names none, invent one concrete, specific location consistent "
        "with the tags and mood, never the portrait's background. "
        "How the image model reads prompts: it renders only what is written as present, so "
        "every clause must state something visible in frame - moods, commentary about the "
        "prompt, and statements about what is absent or omitted render as if named, and "
        "spend no words on them. "
        "Never mention the state tags or write things like 'gaze hidden'. Invent no people "
        "and no props beyond what the setting needs. Output only the paragraph, no "
        "preamble.")


# Character-neutral emotive vocabulary for step 3's expression pool: entries replace
# biased library expressions (see sheet_gen --expr-override) and are all captionable
# variable attributes, so they bind to the trigger word's images, not the keyword.
EMOTION_POOL = [
    "mouth open mid-speech as if caught talking",
    "brows drawn together in deep concentration",
    "lips pressed into a thin firm line",
    "wide genuine grin showing teeth",
    "one eyebrow raised in skeptical doubt",
    "serene calm with eyes nearly closed",
    "grimace of physical effort",
    "soft wonder with slightly parted lips",
    "glistening tearful eyes",
    "contemptuous faint sneer",
    "joyful crinkled eyes of real laughter",
    "resting stern unsmiling face",
    "playful mischievous look with one lifted mouth corner",
    "quiet melancholy mood in the face",
]


def clause(st, hair_override=None, expr_override=None):
    """Turn state tags into explicit prompt clauses, so the reference portrait's
    default head turn / gaze / neutral expression cannot bleed into generations.
    'hidden' values contribute nothing (back views, extreme close-ups).
    hair_override: None = generic hair map, "" = suppress the hair clause (the
    blended paragraph already carries character hair), str = use it verbatim."""
    H = {"frontal": "head straight facing the camera",
         "three_quarter_left": "head turned three-quarter to the left",
         "three_quarter_right": "head turned three-quarter to the right",
         "profile_left": "full profile facing left", "profile_right": "full profile facing right",
         "chin_up": "chin lifted with the face angled upward",
         "chin_down": "chin lowered with eyes raised",
         "over_shoulder_left": "glancing back over the left shoulder",
         "over_shoulder_right": "glancing back over the right shoulder",
         "from_above": "face seen from above", "from_below": "face seen from below",
         "back": "back of the head toward the camera"}
    G = {"lens": "looking into the lens", "off_left": "eyes directed off camera to the left",
         "off_right": "eyes directed off camera to the right", "down": "eyes lowered",
         "up": "eyes lifted upward", "closed": "eyes closed",
         "distant": "unfocused gaze past the camera"}
    E = {"neutral": "calm neutral expression", "soft_smile": "soft closed-mouth smile",
         "laugh": "open laughing expression", "smirk": "raised-brow smirk",
         "pensive": "thoughtful pensive expression", "sad": "sad grieving expression",
         "awe": "expression of awe", "determined": "determined focused expression",
         "tired": "tired relaxed expression", "sensual": "sensual expression"}
    HR = {"voluminous": "hair full of volume", "wind": "hair blown loose by wind",
          "pulled": "hair pulled back", "wet": "wet hair clinging",
          "covered": "hair covered by hood or scarf", "motion": "hair caught in motion"}
    parts = []
    if st.get("head") in H:
        parts.append(H[st["head"]])
    if st.get("gaze") in G:
        parts.append(G[st["gaze"]])
    if expr_override:
        parts.append(expr_override)
    elif st.get("expr") in E:
        parts.append(E[st["expr"]])
    if hair_override is None:
        if st.get("hair") in HR:
            parts.append(HR[st["hair"]])
    elif hair_override:
        parts.append(hair_override)
    return ", ".join(parts)
