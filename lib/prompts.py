"""Character-neutral prompt building blocks for char_gen_flow.

Everything here is language-level vocabulary and clause maps: nothing
character-specific. Character data lives only in run folders (caption text and
blended prompts), never in code.
"""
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
            "raincoat", "pajamas", "smock", "underwear", "joggers", "chinos")


def garment_tokens(text):
    t = text.lower()
    return [g for g in GARMENTS if g in t]


# fallback clothing clause per cloth-domain state tag, appended at prompt assembly when
# a scene text names no garment at all (character-neutral, language-level)
CLOTH_CLAUSE = {"casual": "dressed in simple casual everyday clothes",
                "outerwear": "wearing a warm coat or jacket over simple clothes",
                "athletic": "dressed in athletic wear",
                "seasonal": "dressed in season-appropriate clothes",
                "work": "dressed in practical work clothes",
                "formal": "dressed in smart formal clothes",
                "intimate": "in intimate wear"}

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


def blend_instruction(desc, scene, st, tags=None):
    tag_txt = (" SCENE TAGS: " + ", ".join(tags)) if tags else ""
    return (
        "You write one image-generation prompt. "
        f"CHARACTER, described from the reference photo: {desc} "
        f"BASE SCENE to place her in: {scene} "
        f"SCENE STATES: head={st.get('head')}, gaze={st.get('gaze')}, expression={st.get('expr')}, "
        f"framing={st.get('framing')}, pose={st.get('pose')}, light={st.get('light')}, "
        f"hair={st.get('hair')}, clothing={st.get('cloth')}." + tag_txt + " "
        "Write ONE natural-language paragraph, at most 90 words, of this exact scene with "
        "this character placed in it. Weave in from the character: any prosthetic or implant "
        "the caption describes (state its side explicitly and adapt its visible detail to the "
        "lighting and pose; omit it entirely when the framing is an extreme close-up or the "
        "limb is out of frame); the character's hair exactly as the caption describes it, "
        "never contradicting its colour, length or style, adapted to the scene hair state, "
        "and omitted entirely in extreme close-ups; and one distinctive facial marker from "
        "the caption, only when the framing shows the character's face. Clothing, "
        "accessories "
        "and lighting come ONLY from the BASE SCENE: repeat every garment named there in "
        "the same wording, and import none from the caption, which carries no clothing. "
        "Environment: keep every place the BASE SCENE names verbatim; when it names none, "
        "invent one concrete, specific location consistent with the tags and mood (surface, "
        "background elements, weather, time of day) rather than a bare generic street, and "
        "never the reference photo's background. Invent no people and no props beyond what "
        "the setting needs. Never mention the state tags or write things like "
        "'gaze hidden'. In extreme close-ups describe only the facial fragment in frame. "
        "Output only the paragraph, no preamble.")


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