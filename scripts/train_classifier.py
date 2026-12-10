"""Train and compare two document classifiers: TF-IDF and a LoRA fine-tuned encoder.

Run `uv sync --group ml` first. Everything runs on the CPU. Results go to results/, models to
models/ and both runs to MLflow in data/mlflow.db.
"""

import argparse
import json
import math
import os
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import httpx
import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from neurobase.classification_data import (
    CATEGORIES,
    TEST_TOPICS_PER_CATEGORY,
    load_dataset,
    split_by_topic,
)
from neurobase.config import get_settings

ROOT = Path(__file__).parent.parent
DATASET = ROOT / "samples" / "classification_dataset.csv"
RESULTS = ROOT / "results" / "classification.json"
ADAPTER_DIR = ROOT / "models" / "lora_adapter"
MLFLOW_DB = ROOT / "data" / "mlflow.db"
EXPERIMENT = "document-classification"

SEED = 42
ENCODER = "intfloat/multilingual-e5-small"  # already used for embeddings, so no new download
# Fixed before the first run and never tuned on the test set.
TFIDF = {"analyzer": "char_wb", "ngram_min": 3, "ngram_max": 5, "alpha": 0.1}
LORA = {
    "r": 8, "alpha": 16, "dropout": 0.1, "learning_rate": 1e-3,
    "batch_size": 8, "epochs": 12, "max_tokens": 96,
}  # fmt: skip


def evaluate(truth: pd.Series, predicted: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=CATEGORIES, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CATEGORIES).tolist(),
    }


def train_tfidf(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    # Character n-grams cope with Turkish suffixes, which make most whole words rare.
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer=TFIDF["analyzer"],
                    ngram_range=(TFIDF["ngram_min"], TFIDF["ngram_max"]),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(alpha=TFIDF["alpha"], max_iter=1000, random_state=SEED),
            ),
        ]
    )
    started = time.perf_counter()
    model.fit(train["text"], train["category"])
    seconds = time.perf_counter() - started
    path = ROOT / get_settings().classifier_path
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return {
        **evaluate(test["category"], list(model.predict(test["text"]))),
        "train_seconds": seconds,
        "params": TFIDF,
        "artifact": str(path),
    }


def train_lora(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModelForSequenceClassification.from_pretrained(ENCODER, num_labels=len(CATEGORIES))
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,  # also trains the new classification head
            r=LORA["r"],
            lora_alpha=LORA["alpha"],
            lora_dropout=LORA["dropout"],
            target_modules=["query", "value"],
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()

    def encode(texts: list[str]) -> dict[str, torch.Tensor]:
        return tokenizer(
            texts, padding=True, truncation=True, max_length=LORA["max_tokens"], return_tensors="pt"
        )

    texts = train["text"].tolist()
    labels = torch.tensor([CATEGORIES.index(c) for c in train["category"]])
    steps = math.ceil(len(texts) / LORA["batch_size"]) * LORA["epochs"]
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=LORA["learning_rate"]
    )
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.05, steps)
    rng = np.random.default_rng(SEED)
    losses = []
    model.train()
    started = time.perf_counter()
    for epoch in range(LORA["epochs"]):
        batches = np.array_split(rng.permutation(len(texts)), steps // LORA["epochs"])
        epoch_losses = []
        for batch in batches:
            loss = model(**encode([texts[i] for i in batch]), labels=labels[batch]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            epoch_losses.append(loss.item())
        losses.append(float(np.mean(epoch_losses)))
        print(f"epoch {epoch + 1}: loss {losses[-1]:.3f}", flush=True)
    seconds = time.perf_counter() - started

    model.eval()
    with torch.inference_mode():
        predicted = model(**encode(test["text"].tolist())).logits.argmax(-1).tolist()
    model.save_pretrained(ADAPTER_DIR)
    return {
        **evaluate(test["category"], [CATEGORIES[i] for i in predicted]),
        "train_seconds": seconds,
        "params": {"model": ENCODER, **LORA, "steps": steps, "device": "cpu"},
        "trainable_parameters": trainable,
        "total_parameters": total,
        "epoch_losses": losses,
        "artifact": str(ADAPTER_DIR),
    }


def track(name: str, result: dict, sizes: dict[str, int]) -> str:
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({**result["params"], **sizes, "seed": SEED})
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
        for epoch, loss in enumerate(result.get("epoch_losses", []), start=1):
            mlflow.log_metric("train_loss", loss, step=epoch)
        mlflow.log_dict(
            {"labels": CATEGORIES, "matrix": result["confusion_matrix"]}, "confusion_matrix.json"
        )
        artifact = Path(result["artifact"])
        log = mlflow.log_artifacts if artifact.is_dir() else mlflow.log_artifact
        log(str(artifact), "model")
        return run.info.run_id


def unload_ollama() -> None:
    """Free the GPU and memory that Ollama holds."""
    settings = get_settings()
    try:
        httpx.post(
            f"{settings.ollama_url}/api/generate",
            json={"model": settings.llm_model, "keep_alive": 0},
            timeout=30,
        )
    except httpx.HTTPError:
        print("Ollama is not running, so there is nothing to unload.")


TRAINERS = {"tfidf": train_tfidf, "lora": train_lora}


def main(chosen: list[str]) -> None:
    unload_ollama()
    MLFLOW_DB.parent.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, (MLFLOW_DB.parent / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    train, test = split_by_topic(load_dataset(DATASET), SEED)
    sizes = {"train_texts": len(train), "test_texts": len(test)}
    report = {
        "date": date.today().isoformat(),
        "dataset": {**sizes, "test_topics_per_category": TEST_TOPICS_PER_CATEGORY, "seed": SEED},
        "labels": CATEGORIES,
        "models": {},
    }
    for name in chosen:
        result = TRAINERS[name](train, test)
        result["mlflow_run_id"] = track(name, result, sizes)
        del result["artifact"]
        report["models"][name] = result
        print(name, json.dumps({k: v for k, v in result.items() if k != "epoch_losses"}))
    RESULTS.parent.mkdir(exist_ok=True)
    if RESULTS.exists():
        previous = json.loads(RESULTS.read_text(encoding="utf-8"))["models"]
        report["models"] = {**previous, **report["models"]}
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=list(TRAINERS))
    main(parser.parse_args().models)
