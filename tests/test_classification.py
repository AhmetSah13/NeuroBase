from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from neurobase import classification
from neurobase.classification import suggest_category
from neurobase.classification_data import CATEGORIES, load_dataset, split_by_topic

DATASET = Path(__file__).parent.parent / "samples" / "classification_dataset.csv"


@pytest.fixture(scope="module")
def split():
    return split_by_topic(load_dataset(DATASET), seed=42)


def test_split_holds_out_whole_topics(split):
    train, test = split
    assert (len(train), len(test)) == (80, 32)
    assert not set(train["topic"]) & set(test["topic"])


def test_split_is_balanced_in_both_languages(split):
    assert set(split[1].groupby(["category", "language"]).size()) == {4}


def test_no_test_text_resembles_a_training_text(split):
    """Guards against the same sentence being reused with a few words replaced."""
    train, test = split
    vectorizer = TfidfVectorizer().fit([*train["text"], *test["text"]])
    similarity = vectorizer.transform(test["text"]) @ vectorizer.transform(train["text"]).T
    assert similarity.max() < 0.5


def test_load_dataset_rejects_duplicates(tmp_path):
    path = tmp_path / "data.csv"
    rows = [f"{category}|{category}|aynı metin|text {category}" for category in CATEGORIES]
    path.write_text("\n".join(["category|topic|tr|en", *rows]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


class FakeModel:
    classes_ = np.array(CATEGORIES)

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, texts):
        if self.probabilities is None:
            raise RuntimeError("broken model")
        return np.array([self.probabilities])


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (FakeModel([0.1, 0.1, 0.7, 0.1]), "legal"),
        (FakeModel([0.3, 0.3, 0.2, 0.2]), None),  # not confident enough
        (FakeModel(None), None),
        (None, None),  # not trained yet
    ],
)
def test_suggest_category(monkeypatch, model, expected):
    monkeypatch.setattr(classification, "_load_model", lambda: model)
    suggestion = suggest_category("Some document text.")
    assert (suggestion.category if suggestion else None) == expected
