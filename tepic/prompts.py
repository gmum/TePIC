"""
prompts.py — shared text side of the "concept prototypes" setup.

Used by
  * make_variant.py   (training jsonl  ← raw evidence jsonl)
  * ms_swift/swift/plugin/reward_concept.py   (rewards: tag parsing, length, copy)
  * visualize.py --concept_variant       (inference on ImageNet val)

so the policy sees EXACTLY the same chat in training and at inference.

Goal of the setup: for one input image and ONE of its top-4 ResNet channels,
the policy writes a short prompt for a single, isolated visual concept
(texture / color / shape / pattern / part / material / structure) that makes
FLUX images on which that channel is as pure as possible. The channel is
identified to the policy by LOCAL evidence from the input image itself (where
the channel fires, what that region shows), never by a global class list.
"""
import re
import string

CONCEPT_TYPES = ["texture", "color", "shape", "pattern", "part", "material", "structure"]

_FORMAT = ("Put one or two sentences of reasoning inside <think>...</think> and the final "
           "prompt inside <answer>...</answer>.")

SYSTEM_PROMPTS = {
    # short, single concept, no type tag
    "short": (
        "You explain an image classifier. You get a description of an input image and evidence "
        "about ONE internal feature (channel) of the classifier that fires on that image. Write a "
        "text-to-image prompt that depicts ONLY this single visual concept, so that generated images "
        "activate this feature as purely as possible. The concept must be one of: a surface texture, "
        "a color or color combination, a shape or contour, a repeated pattern or marking, a single "
        "object part, a material, or a structural arrangement (e.g. layering, stacking, grid). "
        "Rules: at most 12 words; name the concept concretely (e.g. 'wrinkled pale-green leaf surface, "
        "macro close-up'); show it isolated and filling the frame; never describe the whole object, "
        "the scene, people or background; do not copy the image description. " + _FORMAT
    ),
    # same + mandatory concept-type tag ("texture: ...") — the tag is stripped before FLUX
    "tag": (
        "You explain an image classifier. You get a description of an input image and evidence "
        "about ONE internal feature (channel) of the classifier that fires on that image. Decide which "
        "single visual concept this feature encodes and write a text-to-image prompt that depicts ONLY "
        "that concept, so that generated images activate this feature as purely as possible. "
        "Start the answer with the concept type and a colon, one of: texture, color, shape, pattern, "
        "part, material, structure. Then at most 12 words naming the concept concretely, shown isolated "
        "and filling the frame. Never describe the whole object, the scene, people or background; do not "
        "copy the image description. Example: <answer>texture: wrinkled pale-green cabbage leaf surface, "
        "macro close-up</answer>. " + _FORMAT
    ),
}

# all 4 channels of one image at once: the model sees every feature's evidence and must
# give each a DIFFERENT single concept (duplicates came from identical evidence per channel)
SYSTEM_PROMPTS["joint"] = (
    "You explain an image classifier. You get a description of an input image and evidence about "
    "FOUR internal features (channels) of the classifier, labelled A, B, C, D, that fire on that image. "
    "For EACH feature write one text-to-image prompt that depicts ONLY the single visual concept this "
    "feature encodes, so that generated images activate that feature and not the other three. The four "
    "concepts must be different from each other: features that sit in the same region usually encode "
    "different aspects of it (e.g. its texture, its color, its shape, a part, a material, a layered or "
    "repeated structure). Each line starts with the letter, then the concept type (texture, color, shape, "
    "pattern, part, material or structure), then 4 to 12 plain words naming the concept, shown isolated "
    "and filling the frame. Never describe the whole scene, people or background; do not copy the image "
    "description. Example answer:\n<answer>\nA: texture: wrinkled pale-green cabbage leaf surface, macro\n"
    "B: color: deep purple and white leaf veins\nC: structure: tightly layered round leaves, cross-section\n"
    "D: shape: smooth round cabbage head silhouette\n</answer>\n" + _FORMAT
)

HINT_MODES = ["none", "crop", "crop_attrs"]
LETTERS = "ABCD"


def build_user_message(ex: dict, hint: str) -> str:
    """ex: one row of the raw evidence jsonl (or the dict built at inference)."""
    lines = [f"Image description: {ex['original_caption']}"]
    if hint == "none":
        return lines[0]
    lines.append("Target feature (one classifier channel that fires on this image):")
    lines.append(f"- it is strongest in the {ex['location']} of the image")
    lines.append(f"- that region shows: {ex['crop_caption']}")
    if hint == "crop_attrs":
        attrs = [f"{k}: {ex.get('crop_' + k, '')}" for k in ("color", "texture", "shape")
                 if ex.get("crop_" + k)]
        if attrs:
            lines.append("- region " + "; ".join(attrs))
    return "\n".join(lines)


def build_joint_user_message(rows, hint: str) -> str:
    """rows = the top-k evidence rows of ONE image, sorted by target_channel_rank."""
    lines = [f"Image description: {rows[0]['original_caption']}",
             f"The classifier uses {len(rows)} features on this image:"]
    for L, r in zip(LETTERS, rows):
        line = f"{L}: strongest in the {r['location']} of the image; that region shows: {r['crop_caption']}"
        if hint == "crop_attrs":
            attrs = [f"{k} {r.get('crop_' + k)}" for k in ("color", "texture", "shape") if r.get("crop_" + k)]
            if attrs:
                line += "; region " + ", ".join(attrs)
        lines.append(line)
    lines.append("Write one prompt per feature, " + ", ".join(LETTERS[:len(rows)]) + ", each a different concept.")
    return "\n".join(lines)


def build_joint_messages(rows, hint: str):
    return [{"role": "system", "content": SYSTEM_PROMPTS["joint"]},
            {"role": "user", "content": build_joint_user_message(rows, hint)}]


_JOINT_LINE = re.compile(r"^\s*\(?([A-D])\)?\s*[:.)\-–]\s*(.+?)\s*$", re.M)


def parse_joint(answer: str, n: int = 4):
    """'A: texture: ...\\nB: color: ...' -> list of n (tag, text); missing -> ('', '')."""
    found = {}
    for m in _JOINT_LINE.finditer(answer):
        found.setdefault(m.group(1).upper(), strip_tag(m.group(2)))
    return [found.get(L, ("", "")) for L in LETTERS[:n]]


def build_messages(ex: dict, system: str, hint: str):
    return [{"role": "system", "content": SYSTEM_PROMPTS[system]},
            {"role": "user", "content": build_user_message(ex, hint)}]


# --------------------------------------------------------------------------- #
# Parsing / text measures (rewards + analysis)
# --------------------------------------------------------------------------- #
_TAG_RE = re.compile(r"^\s*\[?\s*(" + "|".join(CONCEPT_TYPES) + r")s?\s*\]?\s*[:\-–]\s*", re.I)


def parse_answer(completion: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    return (m.group(1) if m else completion).strip()[:1024]


def strip_tag(prompt: str):
    """'texture: wrinkled leaf' -> ('texture', 'wrinkled leaf'); no tag -> ('', prompt)."""
    m = _TAG_RE.match(prompt)
    if not m:
        return "", prompt.strip()
    return m.group(1).lower(), prompt[m.end():].strip()


STOP = {
    "a", "an", "the", "of", "on", "in", "at", "to", "and", "or", "with", "is", "are", "its",
    "it", "as", "by", "for", "from", "into", "this", "that", "these", "those", "some", "very",
    "there", "their", "has", "have", "image", "photo", "picture", "close", "up", "macro",
    "closeup", "shot", "view", "showing", "detailed", "isolated", "frame", "filling",
    "background", "plain", "neutral", "white", "high", "resolution",
}


_SPLIT = re.compile(r"[\s\-_/–—]+|'s\b")


def words(text: str):
    """Words for length / overlap; 'sharks-swimming-close' counts as 3 words."""
    return [w.strip(string.punctuation) for w in _SPLIT.split(text) if w and w.strip(string.punctuation)]


# phrases of the user message the policy must not paste into its prompt
HINT_PHRASES = ["strongest in the", "that region shows", "target feature", "classifier channel",
                "fires on this image", "image description", "region color", "of the image"]


def hint_copy(prompt: str) -> bool:
    p = " ".join(words(prompt)).lower()
    return any(h in p for h in HINT_PHRASES)


def content_words(text: str):
    return {w.lower() for w in words(text) if w.lower() not in STOP and len(w) > 2}


def copy_recall(prompt: str, caption: str) -> float:
    """Fraction of the caption's content words that re-appear in the prompt (1 = full copy)."""
    cw = content_words(caption)
    if not cw:
        return 0.0
    return len(cw & content_words(prompt)) / len(cw)


def longest_common_ngram(prompt: str, caption: str) -> int:
    a = [w.lower() for w in words(prompt)]
    b = [w.lower() for w in words(caption)]
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best
