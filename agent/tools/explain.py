"""Expand short predictions only after checking their type. Never invent visual details."""

import re

from agent.questions import Question


def short_answer(question: Question, raw: str):
    value = raw.strip().rstrip(".!?")
    text = value.lower()
    subject = re.sub(
        r"^(?:are|is) there |^how many ", "", question.model_prompt.lower()
    )
    subject = re.sub(r"(?: are there)? in this image\?$", "", subject)
    if question.answer_type == "presence":
        if text == "yes":
            return (
                f"Yes. The model found visual signs of {subject} in the selected view. "
                f"Use Locate features to see which part of the image most closely resembles {subject}, then check that patch at full resolution."
            )
        return f"The model could not identify {subject} in this view. Small features can be obscured, fall outside the selected area, or occupy only a few pixels. Try focusing on the most likely location."
    if question.answer_type == "count":
        return (
            f"The model’s estimate for {subject} is {value}. It estimates the count from the entire view without marking individual objects. "
            "Use Inspect & count to mark individual objects and compare your total with the estimate. Check boundaries for duplicates."
        )
    if question.answer_type == "rural_urban":
        cue = (
            "closely spaced roofs and a connected street grid"
            if text == "urban"
            else "larger open fields and widely spaced buildings"
        )
        return f"This view looks more {text} to the model. Check for {cue} across the frame. A small crop may miss a transition to another land use."
    if text in ("yes", "no"):
        return (
            f"The model’s answer is {text}. This is a whole-image judgment. "
            "For questions about the location or relationship of two features, focus on the area containing both and check the result against the original."
        )
    return (
        f"The model suggests “{value}” for this view. The answer describes its strongest visual association. "
        "If the image contains several different features, select a smaller area to check which one the answer refers to."
    )
