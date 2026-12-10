"""Optional category suggestion for uploaded documents, from the trained TF-IDF classifier."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from neurobase.config import get_settings

logger = logging.getLogger(__name__)

# The start of a document usually shows its subject.
MAX_CHARS = 5000


@dataclass(frozen=True)
class Suggestion:
    category: str
    confidence: float


@lru_cache(maxsize=1)
def _load_model() -> Any:
    path = Path(get_settings().classifier_path)
    if not path.is_file():
        return None
    import joblib  # slow import, so deferred

    # Joblib files can run code when loaded: only load the file train_classifier.py wrote.
    return joblib.load(path)


def suggest_category(text: str) -> Suggestion | None:
    """Return the likely category, or None without a model or enough confidence. Never raises."""
    try:
        model = _load_model()
        if model is None or not text.strip():
            return None
        probabilities = model.predict_proba([text[:MAX_CHARS]])[0]
    except Exception:  # a suggestion must never stop ingestion
        logger.exception("Category suggestion failed")
        return None
    best = probabilities.argmax()
    if probabilities[best] < get_settings().classifier_min_confidence:
        return None
    return Suggestion(str(model.classes_[best]), round(float(probabilities[best]), 3))
