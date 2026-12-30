"""Character-neutral prompt vocabulary and builders."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


# Hair clauses avoid assuming a character's hair type or colour.
HAIR_SAFE = {"wind": "hair blown loose by wind",
             "wet": "damp hair clinging to the temples",
             "pulled": "hair swept back behind the ears",
             "covered": "hair hidden under hood or scarf",
             "motion": "hair swinging with the movement"}

# Detect whether a prompt already names clothing before adding a fallback.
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


# Add clothing only when a scene prompt names none; intimate wording stays scene-specific.
# Keep nude framing guidance in scene overrides to avoid contradicting the camera angle.
CLOTH_CLAUSE = {"casual": "dressed in simple casual everyday clothes",
                "outerwear": "wearing a warm coat or jacket over simple clothes",
                "athletic": "dressed in athletic wear",
                "seasonal": "dressed in season-appropriate clothes",
                "work": "dressed in practical work clothes",
                "formal": "dressed in smart formal clothes",
                "nude": "completely nude, bare skin with no clothing"}

def apply_overrides(lib, run_dir):
    """Merge run-local scene overrides into the loaded library entries."""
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
    "Describe the person's enduring visual identity in this reference for faithful "
    "recreation. Be comprehensive and precise: include every visible, stable, "
    "distinguishing feature, including subtle or unusual details. Cover apparent age "
    "range and gender presentation only when visually supportable; head and face shape "
    "and proportions; forehead, brows, eye shape, colour and spacing, eyelids, nose, "
    "cheeks, jaw, chin, lips, mouth, teeth and ears; skin tone and texture, freckles, "
    "moles, scars, birthmarks, tattoos and visible asymmetries; hairline, hair colour, "
    "texture, length and style; visible facial or body hair; build and body proportions; "
    "and distinctive anatomy, permanent markings or prosthetic/implanted features. For "
    "such features, describe their exact visible location, shape, colour, material and "
    "components; give left/right from the person's perspective, mirror-corrected. Do not "
    "omit, idealize or normalize unusual traits. Describe only details supported by the "
    "image; mark obscured or uncertain traits as not visible rather than guessing. Focus "
    "on enduring identity, not transient expression, pose, camera angle, lighting or "
    "background. Do not describe clothing, shoes, accessories, jewellery or removable "
    "worn items. Write 200-300 words, or more if needed for completeness, in concise "
    "flowing prose. No preamble, no markdown, no lists.")


def blend_instruction(desc, scene, st, tags=None):
    if isinstance(tags, str):
        tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    tag_txt = (" SCENE TAGS: " + ", ".join(tags)) if tags else ""
    return (
        "Write the prompt for an image model that also receives this person's reference "
        "portrait. The portrait supplies identity only; BASE SCENE and SCENE STATES below "
        "define this photograph, not the portrait's pose, clothing, framing, or background. "
        f"CHARACTER, described from the reference portrait: {desc} "
        f"BASE SCENE to place them in: {scene} "
        f"SCENE STATES: head={st.get('head')}, gaze={st.get('gaze')}, expression={st.get('expr')}, "
        f"framing={st.get('framing')}, pose={st.get('pose')}, light={st.get('light')}, "
        f"hair={st.get('hair')}, clothing={st.get('cloth')}." + tag_txt + " "
        "Write ONE natural-language paragraph of at most 140 words. "
        "Identity: preserve every stable visible trait established by CHARACTER exactly, "
        "including face, hair, body, markings, and devices; do not omit, alter, idealize, "
        "or invent identity traits. "
        "Scene fidelity: treat BASE SCENE as a specification, not inspiration. Preserve "
        "all its concrete details and relationships: framing and viewpoint, action, pose, "
        "body orientation and limb placement, interactions, named objects, location, "
        "clothing and accessories, weather, time, lighting, and expression. Do not omit, "
        "replace, contradict, or embellish them. Apply each SCENE STATE to its named "
        "attribute; if it conflicts with BASE SCENE, the state overrides only that "
        "attribute, and all other scene details stay unchanged. "
        "When the body is visible, make its configuration concrete enough to preserve "
        "the stated action and limb positions. In close-up or bust framing, describe only "
        "what is visible in that frame. Repeat every named garment and place faithfully. "
        "Only where the scene leaves visible clothing unspecified, add clothing consistent "
        "with its stated clothing state; if no location is named, add one specific place "
        "consistent with the tags. Never substitute the portrait's outfit or background, "
        "and invent no people or props. State only visible details, never mention the "
        "instructions or absent elements. Output only the paragraph, with no preamble.")


# Character-neutral expressions diversify poses without binding identity to the trigger.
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
    """Build state clauses so the reference portrait's defaults do not leak into generations."""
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
