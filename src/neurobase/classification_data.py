"""The synthetic training set of the document classifier, and its split."""

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["technical", "finance", "legal", "hr"]
LANGUAGES = ["tr", "en"]
TEST_TOPICS_PER_CATEGORY = 4


def load_dataset(path: Path) -> pd.DataFrame:
    """Return one row per text, with its category, topic and language."""
    wide = pd.read_csv(path, sep="|")
    long = wide.melt(["category", "topic"], LANGUAGES, var_name="language", value_name="text")
    long["text"] = long["text"].str.strip()
    if long.isna().any().any() or long["text"].str.casefold().duplicated().any():
        raise ValueError("The dataset has missing or duplicate texts.")
    if wide["topic"].duplicated().any() or set(wide["category"]) != set(CATEGORIES):
        raise ValueError("The dataset has repeated topics or unexpected categories.")
    return long


def split_by_topic(data: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole topics, so both languages of a topic are always on the same side."""
    rng = np.random.default_rng(seed)
    held_out = np.concatenate(
        [
            rng.choice(np.sort(topics.unique()), TEST_TOPICS_PER_CATEGORY, replace=False)
            for _, topics in data.groupby("category")["topic"]
        ]
    )
    is_test = data["topic"].isin(held_out)
    return data[~is_test].reset_index(drop=True), data[is_test].reset_index(drop=True)
