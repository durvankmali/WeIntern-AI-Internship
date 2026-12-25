import json
import random
import re
from pathlib import Path

from .preprocessing import clean_text


DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "intents.json"


def load_intents(path: Path = DATA_FILE) -> dict:
    """Read the rules once when the chatbot starts."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("intents"), list):
        raise ValueError("Expected a list of intents.")

    if not data["intents"] or not valid_strings(data.get("fallback")):
        raise ValueError("The dataset needs intents and fallback responses.")

    tags = set()
    for intent in data["intents"]:
        if not isinstance(intent, dict):
            raise ValueError("Each intent must be a JSON object.")

        tag = intent.get("tag")
        if not isinstance(tag, str) or not tag.strip() or tag in tags:
            raise ValueError(f"Missing or duplicate intent tag: {tag}")
        tags.add(tag)

        for field in ("keywords", "patterns", "responses"):
            if not valid_strings(intent.get(field), allow_empty=field != "responses"):
                raise ValueError(f"Invalid {field} for {tag}.")

        if not intent["keywords"] and not intent["patterns"]:
            raise ValueError(f"No matching rules for {tag}.")

        for pattern in intent["patterns"]:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid regex for {tag}: {pattern}") from error

    return data


def valid_strings(items, allow_empty: bool = False) -> bool:
    if not isinstance(items, list) or (not items and not allow_empty):
        return False
    return all(isinstance(item, str) and item.strip() for item in items)


def find_intent(message: str, intents: list) -> str:
    """Return the matching tag or ask for clarification if topics overlap."""
    text = clean_text(message)
    words = text.split()
    matches = []

    for intent in intents:
        keyword_match = any(word in words for word in intent["keywords"])
        pattern_match = any(re.search(pattern, text) for pattern in intent["patterns"])

        if keyword_match or pattern_match:
            matches.append(intent["tag"])

    # In "Hi, how do I write a CV?", the CV question takes priority.
    if len(matches) > 1 and "greeting" in matches:
        matches.remove("greeting")

    if len(matches) > 1:
        return "ambiguous"
    if not matches:
        return "fallback"
    return matches[0]


def get_response(message: str, data: dict) -> tuple[str, str]:
    """Return the tag and reply so the terminal can detect a farewell."""
    tag = find_intent(message, data["intents"])

    if tag == "ambiguous":
        return tag, "I found more than one topic. Could you ask about one at a time?"

    for intent in data["intents"]:
        if intent["tag"] == tag:
            return tag, random.choice(intent["responses"])

    return "fallback", random.choice(data["fallback"])
