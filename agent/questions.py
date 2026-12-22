"""Conservative normalization for equivalent, single-image VQA prompts.

Only well-defined, unqualified questions are rewritten. Never erase
negation, quantities, attributes, spatial relations, or temporal constraints.
The original question remains in the report; the canonical model prompt is
recorded separately. This improves repeatability, not model accuracy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Explicit singular/plural pairs avoid destructive generic stemming.
_OBJECTS = {
    "building": "buildings", "road": "roads", "car": "cars",
    "vehicle": "vehicles", "tree": "trees", "house": "houses",
    "bridge": "bridges", "river": "rivers", "lake": "lakes",
    "boat": "boats", "field": "fields", "airplane": "airplanes",
    "ship": "ships", "forest": "forests", "water body": "water bodies",
    "parking lot": "parking lots",
    "mountain": "mountains", "pond": "ponds", "railway": "railways",
    "tank": "tanks", "stadium": "stadiums",
}
_TARGETS = {word: plural for singular, plural in _OBJECTS.items() for word in (singular, plural)}
_MASS = {"water", "vegetation", "snow", "sand", "grass", "flooding"}
_GROUP = "|".join(re.escape(word) for word in sorted(_TARGETS, key=len, reverse=True))
_PRESENCE_GROUP = _GROUP + "|" + "|".join(sorted(_MASS))
_LOCATION = r"(?: (?:in|on) (?:this|the) (?:satellite |aerial )?(?:image|picture|photo|scene|view)| here)?"
_END = r"[?.!]?"
_PRESENCE = (
    rf"(?:is there|are there|(?:can|could) (?:you|we) see|do you see)(?: any| a| an)? (?P<target>{_PRESENCE_GROUP})(?: visible| present)?{_LOCATION}{_END}",
    rf"(?:does (?:this|the) (?:image|picture|photo|scene|view) (?:contain|show|have))(?: any| a| an)? (?P<target>{_PRESENCE_GROUP}){_END}",
    rf"(?:is|are) (?:any |a |an )?(?P<target>{_PRESENCE_GROUP}) (?:visible|present){_LOCATION}{_END}",
)
_COUNT = (
    rf"how many (?P<target>{_GROUP})(?: (?:are there|are visible|are present|(?:can|could) (?:you|we) see|do you see|are))?{_LOCATION}{_END}",
    rf"(?:count|(?:what is|what's|tell me) the number of) (?:the )?(?P<target>{_GROUP}){_LOCATION}{_END}",
)
# A singular noun in an unqualified 'how many' is only a grammatical error,
# not a different count request. Do not rewrite 'the building' or 'one building'.


@dataclass(frozen=True)
class Question:
    model_prompt: str
    answer_type: str | None = None


def canonical_question(query: str) -> Question:
    normalized = " ".join(query.strip().lower().split())
    normalized = re.sub(r"^(?:please |(?:can|could) you tell me |tell me )", "", normalized)
    # A few exact scene-level equivalence classes, not fuzzy semantic matches.
    if re.fullmatch(rf"(?:what (?:is visible|can (?:you|we) see|do you see)){_LOCATION}{_END}", normalized) or re.fullmatch(r"what is (?:in|on) (?:this|the) (?:image|picture|photo|scene)[?.!]?", normalized):
        return Question("What is visible in this image?", "description")
    if re.fullmatch(rf"(?:is (?:this|the) (?:area|scene|image) (?:urban or rural|rural or urban)|(?:urban or rural|rural or urban)){_END}", normalized):
        return Question("Is this area rural or urban?", "rural_urban")
    # Avoid collapsing distinct questions (e.g. "are there buildings near a
    # river?", "are there no buildings?", "are there two buildings?").
    for kind, patterns in (("presence", _PRESENCE), ("count", _COUNT)):
        for pattern in patterns:
            match = re.fullmatch(pattern, normalized)
            if match:
                target = _TARGETS.get(match["target"], match["target"])
                prompt = (
                    f"{'Is' if target in _MASS else 'Are'} there {target} in this image?" if kind == "presence"
                    else f"How many {target} are there in this image?"
                )
                return Question(prompt, kind)
    return Question(query.strip())


def answer_matches_type(answer: str, kind: str | None) -> bool:
    """Reject plainly incompatible output, without inventing or verifying counts."""
    if not answer.strip():
        return False
    text = answer.strip().lower().rstrip(".!?")
    if kind == "presence":
        return text in {"yes", "no"}
    if kind == "rural_urban":
        return text in {"rural", "urban"}
    if kind == "count":
        # The trained RSVQA models may return coarse numeric ranges rather
        # than exact counts; preserve the interval as generated.
        number = r"(?:[0-9]+(?:,[0-9]{3})*|zero|one|two|three|four|five|six|seven|eight|nine|ten)"
        return bool(re.fullmatch(
            rf"(?:{number}|(?:more|less|fewer) than {number}|(?:at least|at most) {number}|between {number} and {number}|{number}\s*[-–]\s*{number})", text
        ))
    return True
