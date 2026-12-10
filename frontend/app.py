import json
import os
from collections.abc import Iterator

import httpx
import streamlit as st

API_URL = os.environ.get("NEUROBASE_API_URL", "http://127.0.0.1:8010")
REQUEST_TIMEOUT_SECONDS = 320  # slightly above the API's own chat timeout
REFRESH_INTERVAL = "3s"
STATUS_LABELS = {
    "pending": ":gray[Pending]",
    "processing": ":orange[Processing]",
    "ready": ":green[Ready]",
    "failed": ":red[Failed]",
}


STRATEGY_LABELS = {
    "vector": "Vector (pgvector)",
    "hybrid": "Hybrid (vector and full text)",
    "hybrid_rerank": "Hybrid with reranking",
    "elasticsearch": "Elasticsearch (experiment)",
    "qdrant": "Qdrant (experiment)",
}


def call_api(method: str, path: str, **kwargs) -> httpx.Response | None:
    """Call the API, showing any failure in the page and returning None."""
    try:
        response = httpx.request(
            method, f"{API_URL}{path}", timeout=REQUEST_TIMEOUT_SECONDS, **kwargs
        )
    except httpx.HTTPError:
        st.error(f"The API is not reachable at {API_URL}.")
        return None
    if response.is_error:
        st.error(error_detail(response))
        return None
    return response


def error_detail(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return f"The API returned HTTP {response.status_code}."
    return detail if isinstance(detail, str) else "The request is invalid."


def plain(text: str) -> str:
    """Escape Markdown so document names and model output render literally."""
    return "".join(f"\\{ch}" if ch in r"\`*_{}[]()#+-.!|<>~$:" else ch for ch in text)


def source_label(passage: dict) -> str:
    page = f", page {passage['page']}" if passage["page"] else ""
    return f"[{passage['number']}] {passage['filename']}{page}"


def sidebar(config: dict) -> dict:
    with st.sidebar:
        st.header("Settings")
        models = config["installed_models"] or [config["llm_model"]]
        default = models.index(config["llm_model"]) if config["llm_model"] in models else 0
        settings = {
            "model": st.selectbox("Model", models, index=default),
            "temperature": st.slider("Temperature", 0.0, 1.0, 0.0, 0.1),
            "strategy": st.selectbox(
                "Retrieval strategy",
                config["retrieval_strategies"],
                format_func=lambda key: STRATEGY_LABELS.get(key, key),
                help="Basic mode only. Reranking is slower and downloads its model on first "
                "use. The experiments need their service running and an index; see the README.",
            ),
            "top_k": st.slider("Passages to retrieve", 1, 10, config["default_top_k"]),
            "min_similarity": st.slider(
                "Minimum similarity",
                0.0,
                1.0,
                config["default_min_similarity"],
                0.01,
                help="Applies to vector matches. E5 scores usually fall between 0.7 and 0.9, even "
                "for unrelated text.",
            ),
        }
        st.caption(f"Embeddings: {config['embedding_model']}")
        if config["llm_model"] not in config["installed_models"]:
            st.warning(f"Ollama is offline or {config['llm_model']} is not installed.")
    return settings


def choose_conversation() -> None:
    response = call_api("GET", "/conversations")
    conversations = {c["id"]: c["title"] for c in response.json()} if response else {}
    current = st.session_state.get("conversation")
    options = [None, *conversations]
    with st.sidebar:
        st.header("Conversations")
        chosen = st.selectbox(
            "Conversation",
            options,
            index=options.index(current) if current in options else 0,
            format_func=lambda key: conversations.get(key, "New conversation"),
        )
        st.session_state["conversation"] = chosen
        if chosen and st.button("Delete conversation"):
            call_api("DELETE", f"/conversations/{chosen}")
            st.session_state["conversation"] = None
            st.rerun()


def chat_tab(settings: dict) -> None:
    mode = st.segmented_control(
        "Mode",
        ["basic", "agent"],
        default="basic",
        required=True,
        format_func={"basic": "Basic RAG", "agent": "Agent"}.get,
        help="Agent mode plans, calls tools and checks each claim. It takes longer and always "
        "uses the default model and search settings.",
    )
    if conversation := st.session_state.get("conversation"):
        response = call_api("GET", f"/conversations/{conversation}/messages")
        for message in response.json() if response else []:
            show_message(message)
    history = st.container()
    query = st.chat_input("Ask about your documents", max_chars=1000)
    if query and query.strip():
        request = {
            "query": query.strip(),
            "mode": mode,
            "conversation_id": st.session_state.get("conversation"),
            **settings,
        }
        with history:
            finished = stream_chat(request)
        if finished:
            st.rerun()  # redraw from the stored conversation


def stream_chat(request: dict) -> bool:
    """Show one streamed exchange. Return whether an answer was stored."""
    with st.chat_message("user"):
        st.markdown(plain(request["query"]))
    with st.chat_message("assistant"):
        progress = st.status("Working", expanded=True)
        draft = st.empty()
        try:
            for event, data in chat_events(request):
                if event == "conversation":
                    st.session_state["conversation"] = data["id"]
                elif event == "draft":
                    draft.markdown(plain(data["text"]))
                elif event == "final":
                    return True
                elif event == "error":
                    progress.update(label="Failed", state="error")
                    st.error(data["detail"])
                    return False
                else:
                    progress.markdown(trace_line({"event": event, **data}))
        except httpx.HTTPError:
            progress.update(label="Failed", state="error")
            st.error(f"The connection to the API at {API_URL} was lost.")
    return False


def chat_events(request: dict) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) pairs from the API's server-sent events."""
    with httpx.stream(
        "POST", f"{API_URL}/chat", json=request, timeout=REQUEST_TIMEOUT_SECONDS
    ) as response:
        if response.is_error:
            response.read()
            yield "error", {"detail": error_detail(response)}
            return
        event = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                yield event, json.loads(line.removeprefix("data: "))


def trace_line(item: dict) -> str:
    """Describe one workflow event."""
    detail = plain(str(item.get("detail") or ""))
    seconds = f" :gray[{item['at_ms'] / 1000:.1f} s]" if "at_ms" in item else ""
    match item["event"]:
        case "tool_call":
            arguments = plain(json.dumps(item["args"], ensure_ascii=False))
            return f":blue-badge[MCP tool] **{plain(item['name'])}** {arguments}{seconds}"
        case "tool_result":
            outcome = "returned" if item["ok"] else "failed:"
            return f":blue-badge[MCP tool] {plain(item['name'])} {outcome} {detail}{seconds}"
        case "guardrail":
            return f":orange-badge[Guardrail] {detail}{seconds}"
    if item["status"] == "started":
        return f":gray-badge[{plain(item['name'])}] started{seconds}"
    return f":green-badge[{plain(item['name'])}] {detail}{seconds}"


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        payload = message["payload"]
        if message["role"] == "user":
            st.markdown(plain(message["content"]))
            return
        if not payload["sufficient_evidence"]:
            st.warning(message["content"])
        else:
            st.markdown(plain(message["content"]))
        for passage in payload["citations"]:
            with st.expander(plain(source_label(passage))):
                if passage["similarity"] is not None:
                    st.caption(f"Cosine similarity {passage['similarity']:.3f}")
                st.text(passage["text"])
        with st.expander("Workflow"):
            for item in payload["trace"]:
                st.markdown(trace_line(item))
        st.caption(f"{payload['mode']} mode, {payload['total_ms'] / 1000:.1f} s")
        if payload["sufficient_evidence"]:
            show_report(message)


def show_report(message: dict) -> None:
    report = message["report"]
    key = f"report-{message['id']}"
    if report is None:
        if st.button("Create report", key=key):
            call_api("POST", f"/messages/{message['id']}/report")
            st.rerun()
        return
    with st.expander(f"Report: {report['status']}", expanded=report["status"] == "pending"):
        st.text(report["content"])
        if report["status"] == "pending":
            st.caption("Review the report. It can be exported only after you approve it.")
            for label, approve in (("Approve", True), ("Reject", False)):
                if st.button(label, key=f"{key}-{label}"):
                    call_api("POST", f"/reports/{report['id']}/decision", json={"approve": approve})
                    st.rerun()
    if report["status"] == "approved" and (
        exported := call_api("GET", f"/reports/{report['id']}/export")
    ):
        st.download_button(
            "Export report", exported.content, f"{key}.md", "text/markdown", key=f"{key}-export"
        )


def documents_tab(config: dict) -> None:
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            f"PDF, DOCX, TXT or Markdown, up to {config['max_upload_bytes'] // 1024**2} MB each",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Upload", type="primary")
    if submitted:
        for file in files:
            st.caption(plain(file.name))
            if call_api("POST", "/documents", files={"file": (file.name, file.getvalue())}):
                st.success("Uploaded. Processing has started.")
    document_list()


@st.fragment(run_every=REFRESH_INTERVAL)
def document_list() -> None:
    response = call_api("GET", "/documents")
    if response is None:
        return
    documents = response.json()
    if not documents:
        st.info("No documents yet. Upload one to start asking questions.")
    for document in documents:
        with st.container(border=True):
            info, status, action = st.columns([6, 2, 2], vertical_alignment="center")
            pages = f", {document['page_count']} pages" if document["page_count"] else ""
            info.markdown(f"**{plain(document['filename'])}**")
            info.caption(
                f"{document['size_bytes'] / 1024:.1f} KB, {document['chunk_count']} chunks{pages}"
            )
            if category := document["suggested_category"]:
                confidence = document["category_confidence"]
                info.caption(f"Suggested category: {category} ({confidence:.0%})")
            status.markdown(STATUS_LABELS[document["status"]])
            if action.button("Delete", key=document["id"]):
                call_api("DELETE", f"/documents/{document['id']}")
                st.rerun(scope="fragment")
            if document["error"]:
                st.error(document["error"])


st.set_page_config(page_title="NeuroBase", page_icon=":material/description:")
st.title("NeuroBase")
st.caption("Ask questions about your documents. Everything runs on this computer.")

config_response = call_api("GET", "/config")
if config_response is None:
    st.stop()
app_config = config_response.json()
choose_conversation()
chosen_settings = sidebar(app_config)
ask_view, documents_view = st.tabs(["Ask", "Documents"])
with ask_view:
    chat_tab(chosen_settings)
with documents_view:
    documents_tab(app_config)
