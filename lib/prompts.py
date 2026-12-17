"""Character-neutral prompt building blocks for char_gen_flow.

Everything here is language-level vocabulary and clause maps: nothing
character-specific. Character data lives only in run folders (caption text and
blended prompts), never in code.
"""
import json
import re
import unicodedata
from pathlib import Path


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


# garments that cover the whole arm: when a scene names one (or "long sleeves"), the
# blended implant mention must not describe the covered forearm - scene_blend retries
# with an occlusion reminder and the audit warns if full-length wording survives
COVERING = ("coat", "jacket", "hoodie", "sweater", "sweatshirt", "blazer", "suit",
            "parka", "anorak", "windbreaker", "raincoat", "cardigan", "turtleneck",
            "jumpsuit", "overalls")


def covering_tokens(text):
    t = norm(text)
    hits = [c for c in COVERING if re.search(r"\b" + re.escape(c) + r"\b", t)]
    if "long sleeve" in t:
        hits.append("long sleeves")
    return hits


# arm-position control: only ~a quarter of the library names arms/hands in the scene
# text; elsewhere the reference photo's arm position is the only default and bleeds
# into every generation (e.g. a raised prosthetic hand). ARMANY detects scene-owned
# limb wording (those scenes keep their own arms); ARM_POOL supplies posture clauses
# appended at assembly time (sheet_gen), deterministic per scene or varied per
# variant. RAISED flags likely reference-bleed wording for reporting.
#
# Pool design (user decision 2026-12-17): posture is IMPLIED through stance and
# setting interaction, never stated with limb words - naming arms/hands risks an
# organic-limb association that fights the implant's rendering. Entries stay
# character-neutral and limb-word-free (no arm/hand/finger/elbow/wrist/shoulder).
ARMANY = re.compile(r"\b(?:fore)?arms?\b|\bhands?\b|\bfingers?\b|\belbows?\b|\bwrists?\b",
                    re.I)
RAISED = re.compile(r"\brais(?:ed|ing)\b|\blift(?:ed|ing)\b|\babove her head\b", re.I)

ARM_POOL = [
    "standing with her weight shifted to one side",
    "leaning back against the surface behind her",
    "seated with an easy, settled posture",
    "her stance grounded and unhurried",
    "turned slightly away, body language at ease",
    "standing straight with a loose, natural posture",
]


def arm_clause(sid, st, pool=None, idx=None):
    """Posture clause for scenes whose text names no limbs; None when arms are
    out of frame (extreme close-up) or the pose dictates them (supine). idx
    overrides the deterministic per-scene pick (--vary-pose)."""
    if st.get("framing") == "extreme_close" or st.get("pose") in ("hidden", "supine"):
        return None
    pool = pool or ARM_POOL
    return pool[(idx if idx is not None else sid * 5 + 3) % len(pool)]


# caption-level implant detector and full-length limb terms: implant checks activate
# only when the character's own caption describes a device (reference-agnostic), and
# occlusion guards fire only when a covered limb is described at full length -
# visible-part wording like "hand at a cuff" must pass untouched
IMPL_CAP = re.compile(r"prosthetic|prosthesis|implant|cybernetic|robotic|chrome|"
                      r"metallic|mechanical", re.I)
IMPL_FULL = re.compile(r"forearm|upper arm|elbow|shoulder|thigh|knee", re.I)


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

# location/environment vocabulary: verifies that a blend preserved the scene's
# environment wording and flags prompts with no environment at all, which otherwise
# inherit the reference photo's background
ENVIRONMENT = ("market", "street", "alley", "rooftop", "cafe", "café", "restaurant", "bar",
               "club", "lounge", "gym", "office", "studio", "bedroom", "kitchen", "bathroom",
               "shower", "locker", "classroom", "library", "museum", "gallery", "stage",
               "lobby", "hallway", "corridor", "stairs", "stairway", "courtyard", "balcony",
               "window", "park", "garden", "playground", "pool", "beach", "shore", "surf",
               "sea", "ocean", "wave", "rock", "lake", "river", "waterfall", "forest",
               "woods", "mountain", "hill", "field",
               "meadow", "desert", "dune", "farm", "barn", "vineyard", "orchard", "temple",
               "shrine", "church", "graveyard", "factory", "warehouse", "garage", "parking",
               "construction", "shop", "store", "stall", "bazaar", "mall", "harbor", "dock",
               "pier", "subway", "train", "station", "bus", "tram", "bridge", "tunnel",
               "highway", "road", "avenue", "boulevard", "sidewalk", "crosswalk",
               "intersection", "plaza", "square", "room", "house", "apartment", "loft",
               "attic", "basement", "greenhouse", "onsen", "sauna", "camp", "ruins",
               "boardwalk", "wall", "rooftops", "seaside", "coast", "cliff", "bed", "sofa",
               "desk", "counter", "table")


def env_tokens(text):
    t = text.lower()
    return [e for e in ENVIRONMENT if e in t]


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
BLEND_INSTR_VERSION = 3

# reference-agnostic implant-consistency rule: keyed off the caption (any character
# with a device gets it, any character without does not), never hardcoded prosthetics
IMPL_CONSISTENCY = (" If the caption describes an implant, never let both arms or both "
                    "hands read as organic flesh: where both limbs are visible, describe "
                    "the implanted side with its implant wording and the other side as "
                    "organic skin, and avoid collective phrases like 'her arms' or 'both "
                    "hands' that make the implanted side read as flesh.")


def blend_instruction(desc, scene, st, tags=None):
    tag_txt = (" SCENE TAGS: " + ", ".join(tags)) if tags else ""
    impl_rule = IMPL_CONSISTENCY if IMPL_CAP.search(desc) else ""
    return (
        "You write one image-generation prompt. "
        f"CHARACTER, described from the reference photo: {desc} "
        f"BASE SCENE to place her in: {scene} "
        f"SCENE STATES: head={st.get('head')}, gaze={st.get('gaze')}, expression={st.get('expr')}, "
        f"framing={st.get('framing')}, pose={st.get('pose')}, light={st.get('light')}, "
        f"hair={st.get('hair')}, clothing={st.get('cloth')}." + tag_txt + " "
        "Write ONE natural-language paragraph, at most 140 words, of this exact scene with "
        "this character placed in it. Weave in from the character: any prosthetic or implant "
        "the caption describes (state its side explicitly and adapt its visible detail to the "
        "lighting and pose; omit it entirely when the framing is an extreme close-up or the "
        "limb is out of frame; when the scene's clothing covers the limb, mention only the "
        "portion that stays visible, such as a mechanical hand at a cuff, and never the "
        "covered sections); the character's hair exactly as the caption describes it, "
        "never contradicting its colour, length or style, adapted to the scene hair state, "
        "and omitted entirely in extreme close-ups. Character showcase: name at least two "
        "distinctive features the caption establishes that the framing allows (facial "
        "markers, hair as styled here, any marking or device), so she reads unmistakably "
        "as herself. Clothing, "
        "accessories "
        "and lighting come ONLY from the BASE SCENE: repeat every garment named there in "
        "the same wording, and import none from the caption, which carries no clothing. "
        "Enrich each named garment with one concrete detail consistent with the scene and "
        "its weather or activity (fabric texture, fit, how it is worn - sleeves pushed up, "
        "jacket open, collar turned up, hem tucked), but never add a garment the scene does "
        "not name, and never show any unnamed garment beneath the scene's clothing - no "
        "tank top at a neckline or under an open coat. "
        "When the clothing state is intimate or nude, keep the base scene's intimacy or "
        "nudity wording verbatim, add no garment it does not name, and for nude keep the "
        "stated camera angle or covering, describing only what is present (skin, water, "
        "steam, light, furniture). "
        "Environment: keep every place the BASE SCENE names verbatim; when it names none, "
        "invent one concrete, specific location consistent with the tags and mood (surface, "
        "background elements, weather, time of day) rather than a bare generic street, and "
        "never the reference photo's background. Pose: state the full body configuration "
        "in concrete physical terms - what supports her weight, the torso orientation, and "
        "where each visible arm and hand is and what it touches or holds - so someone who "
        "cannot see the image could reconstruct every limb position exactly; leave nothing "
        "implicit or generic, and choose a configuration clearly distinct from a neutral "
        "upright front stance unless the scene demands it; for dynamic actions also state "
        "what she is planted on and which limb leads, so the anatomy stays coherent; never "
        "copy the reference photo's arm or body position." + impl_rule + " "
        "Handling: when the scene has her handling an object, say which hand does what and "
        "the exact contact (fingers around a handle, palm flat on a surface), and give the "
        "other hand its own placement. Style: every clause must carry something visible in "
        "frame; ban abstract mood phrasing (quiet focus, silence, as-if similes, "
        "personified emotion) and spend spare words on concrete visual detail. Never use "
        "negations or meta-commentary about what is absent ('no X', 'without X', "
        "'X absent'): describe only what is present. In extreme close-ups describe only "
        "the facial fragment in frame - nothing about torso, clothing, shoulders or "
        "implants, present or absent. Invent no people and no props beyond what "
        "the setting needs. Never mention the state tags or write things like "
        "'gaze hidden'. Output only the paragraph, no preamble.")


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