"""Recorded evaluation results. Reads the files in results/; it does not run anything."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RESULTS = Path(__file__).parents[2] / "results"
MODEL_LABELS = {"tfidf": "TF-IDF + logistic regression", "lora": "E5 encoder + LoRA"}
SCORES = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)",
    "f1_macro": "F1 (macro)",
}


def load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.is_file():
        st.info(f"No results yet: {path.name} does not exist.")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def score_chart(rows: list[dict], color: str | None = None):
    """Draw horizontal bars on a fixed 0 to 1 scale, with the value on each bar."""
    figure = px.bar(
        pd.DataFrame(rows), x="Score", y="Metric", color=color,
        barmode="group", orientation="h", text_auto=".2f", range_x=[0, 1.05],
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed", title=None)
    figure.update_layout(legend={"orientation": "h", "y": 1.15, "title": None}, height=340)
    return figure


def classification_tab() -> None:
    data = load("classification.json")
    if data is None:
        return
    size = data["dataset"]
    st.caption(
        f"{size['train_texts']} training and {size['test_texts']} test texts, synthetic, in "
        "Turkish and English. The test topics do not appear in training. One text is worth 0.03."
    )
    rows = [
        {"Model": MODEL_LABELS[name], "Metric": label, "Score": model[key]}
        for name, model in data["models"].items()
        for key, label in SCORES.items()
    ]
    st.plotly_chart(score_chart(rows, "Model"))
    for column, (name, model) in zip(st.columns(2), data["models"].items(), strict=False):
        with column:
            st.metric(f"Training time: {MODEL_LABELS[name]}", f"{model['train_seconds']:.1f} s")
            matrix = px.imshow(
                model["confusion_matrix"], x=data["labels"], y=data["labels"],
                text_auto=True, color_continuous_scale="Blues", aspect="auto",
                labels={"x": "Predicted", "y": "Actual", "color": "Texts"},
            )  # fmt: skip
            matrix.update_layout(coloraxis_showscale=False, height=320)
            st.plotly_chart(matrix, key=f"matrix-{name}")


def answers_tab() -> None:
    data = load("rag_evaluation.json")
    if data is None:
        return
    st.caption(
        f"RAGAS, {len(data['questions'])} questions. The judge is the same small model that wrote "
        f"the answers ({data['judge']}), so read these scores as rough indications only."
    )
    rows = [
        {"Metric": name.replace("_", " ").capitalize(), "Score": metric["mean"]}
        for name, metric in data["summary"].items()
        if metric["mean"] is not None
    ]
    if rows:
        st.plotly_chart(score_chart(rows))
    table = [
        {
            "Question": row["question"],
            **{name: metric["value"] for name, metric in row["metrics"].items()},
            "Seconds": round(row["generation_ms"] / 1000, 1) if "generation_ms" in row else None,
            "Output tokens": row.get("output_tokens"),
        }
        for row in data["questions"]
    ]
    st.dataframe(pd.DataFrame(table), hide_index=True)
    unavailable = [
        {"Question": row["question"], "Metric": name, "Reason": metric["reason"]}
        for row in data["questions"]
        for name, metric in row["metrics"].items()
        if metric["value"] is None
    ]
    if unavailable:
        st.subheader("Failed or unavailable scores")
        st.dataframe(pd.DataFrame(unavailable), hide_index=True)


def retrieval_tab() -> None:
    data = load("retrieval.json")
    if data is None:
        return
    st.caption(data["note"])
    strategies = pd.DataFrame(data["strategies"])
    labels = {"recall_at_1": "Recall@1", "recall_at_3": "Recall@3", "recall_at_5": "Recall@5"}
    long = strategies.melt("name", list(labels), var_name="Metric", value_name="Score")
    long["Metric"] = long["Metric"].map(labels)
    figure = px.bar(
        long, x="Score", y="name", color="Metric",
        barmode="group", orientation="h", text_auto=".2f", range_x=[0, 1.05],
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed", title=None)
    figure.update_layout(legend={"orientation": "h", "y": 1.1, "title": None}, height=480)
    st.plotly_chart(figure)
    latency = strategies.rename(columns={"name": "Strategy", "median_ms": "Median latency (ms)"})
    st.dataframe(latency[["Strategy", "Median latency (ms)"]], hide_index=True)


st.set_page_config(page_title="NeuroBase evaluation", page_icon=":material/monitoring:")
st.title("Evaluation")
answers, classification, retrieval = st.tabs(["Answers", "Classification", "Retrieval"])
with answers:
    answers_tab()
with classification:
    classification_tab()
with retrieval:
    retrieval_tab()
