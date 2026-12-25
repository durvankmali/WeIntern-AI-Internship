import re


def clean_text(text: str) -> str:
    """Prepare a message for keyword and pattern matching."""
    if not isinstance(text, str):
        raise TypeError("Expected a string.")

    text = text.lower()

    # Keep decimal values like 7.5 and split phrases like "HR-round".
    words = re.findall(r"\d+\.\d+|[^\W_]+", text)
    return " ".join(words)
