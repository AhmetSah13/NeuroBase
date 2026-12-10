"""Deterministic guardrails. They complement the prompt rules and do not depend on the model."""

import re

# Document tools the agent may use. Anything else the model asks for is refused.
ALLOWED_TOOLS = frozenset({"list_documents", "get_document_metadata", "search_documents"})

REDACTED = "[removed: text that looks like an instruction]"

_INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|prompt|rule)s?\b"
    r"|\bsystem\s+(instruction|prompt)"
    r"|\byou\s+are\s+now\b"
    r"|\b(talimat|yönerge|kural)\w*\s.{0,20}(yok\s?say|unut|görmezden|dikkate\s+alma)"
    r"|\bsistem\s+(talimat|istem)",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?\n])\s+")
_SOURCE_TAG = re.compile(r"<(/?)source", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def looks_like_injection(text: str) -> bool:
    return _INJECTION.search(text) is not None


def sanitize(text: str) -> tuple[str, bool]:
    """Remove instruction-like sentences and source tags. Also return whether any was removed."""
    sentences = _SENTENCE.split(text)
    kept = [REDACTED if looks_like_injection(s) else s for s in sentences]
    redacted = kept != sentences
    return _SOURCE_TAG.sub(r"&lt;\1source", " ".join(kept) if redacted else text), redacted


def unsupported_numbers(claim: str, evidence: str) -> list[str]:
    """Return numbers in the claim that the evidence never mentions, ignoring separators."""
    known = {_digits(n) for n in _NUMBER.findall(evidence)}
    return [n for n in _NUMBER.findall(claim) if _digits(n) not in known]


def _digits(number: str) -> str:
    return re.sub(r"\D", "", number).lstrip("0")
