"""Streamlit interface for the Fieldnotes investigation desk."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import config
from core.ingestion import load_questions
from main import build_system, run_investigation

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    :root {{
        --paper: {config.COLORS['paper']};
        --surface: {config.COLORS['surface']};
        --surface-alt: {config.COLORS['surface_alt']};
        --terra: {config.COLORS['terracotta']};
        --terra-dark: {config.COLORS['terracotta_dark']};
        --ink: {config.COLORS['ink']};
        --muted: {config.COLORS['muted']};
        --line: {config.COLORS['line']};
        --sage: {config.COLORS['sage']};
    }}
    .stApp {{ background: var(--paper); color: var(--ink); }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{
        background: #EEE6DA;
        border-right: 1px solid var(--line);
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.4rem; }}
    .block-container {{ max-width: 1450px; padding-top: 2.1rem; padding-bottom: 4rem; }}
    h1, h2, h3 {{ color: var(--ink); font-family: Georgia, 'Times New Roman', serif; letter-spacing: -0.025em; }}
    h1 {{ font-size: clamp(2.2rem, 4vw, 3.4rem) !important; font-weight: 500 !important; }}
    h2 {{ font-weight: 500 !important; }}
    p, label, .stCaption {{ color: var(--ink); }}
    .eyebrow {{ color: var(--terra-dark); text-transform: uppercase; letter-spacing: .16em; font-size: .70rem; font-weight: 700; }}
    .intro-line {{ color: var(--muted); font-size: 1.03rem; max-width: 760px; line-height: 1.7; }}
    .rule {{ border: 0; border-top: 1px solid var(--line); margin: 1.2rem 0 1.6rem; }}
    .paper-card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.15rem 1.3rem; }}
    .small-label {{ color: var(--muted); text-transform: uppercase; letter-spacing: .12em; font-size: .68rem; font-weight: 700; }}
    .source-title {{ font-weight: 650; color: var(--ink); }}
    .source-meta {{ color: var(--muted); font-size: .82rem; }}
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{
        background: var(--terra); color: #FFFCF7; border: 1px solid var(--terra);
        border-radius: 8px; padding: .55rem 1.15rem; font-weight: 650;
    }}
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
        background: var(--terra-dark); border-color: var(--terra-dark); color: white;
    }}
    .stTextArea textarea {{ background: var(--surface); border: 1px solid var(--line); border-radius: 9px; color: var(--ink); }}
    [data-testid="stMetric"] {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: .8rem 1rem; }}
    [data-testid="stMetricLabel"] {{ color: var(--muted); }}
    [data-testid="stMetricValue"] {{ color: var(--terra-dark); }}
    div[data-testid="stExpander"] {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }}
    .stAlert {{ border-radius: 9px; }}
    a {{ color: var(--terra-dark) !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_system():
    return build_system()


@st.cache_data(show_spinner=False)
def get_sample_questions():
    return load_questions()


with st.sidebar:
    st.markdown('<div class="eyebrow">NexusAI · Task 02</div>', unsafe_allow_html=True)
    st.markdown("## Fieldnotes")
    st.caption("A document investigation desk")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    st.markdown("**Workspace**")
    st.write("MultiHop-RAG corpus")
    st.caption(f"Retrieval mode · {config.SEARCH_MODE.title()}")
    st.caption(f"Results per search · {config.TOP_K}")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown("**How to use**")
    st.caption("Ask a question that needs information from more than one article. The agent searches, follows links between entities, and cites the documents it used.")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.caption("Fieldnotes is limited to the documents in the selected dataset. It does not browse the live web.")

st.markdown('<div class="eyebrow">Research workspace / Multi-document analysis</div>', unsafe_allow_html=True)
st.title("Follow the evidence.")
st.markdown(
    '<div class="intro-line">Investigate a question across articles, trace the connections between entities, and keep every conclusion tied to its source.</div>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

try:
    with st.spinner("Preparing the document index on first launch…"):
        system = get_system()
except Exception as exc:
    st.error(f"The research workspace could not be loaded: {exc}")
    st.info(
        "Check that corpus.json and MultiHopRAG.json are in the configured data folder, "
        "and that the project dependencies are installed."
    )
    st.stop()

try:
    device_info = system["embedder"].device_summary()
except Exception:
    device_info = {"device": "unknown", "cuda_device": "Unknown"}

metric_columns = st.columns(3)
metric_columns[0].metric("Source documents", f"{len(system['documents']):,}")
metric_columns[1].metric("Searchable passages", f"{len(system['chunks']):,}")
metric_columns[2].metric("Embedding device", str(device_info.get("device", "unknown")).upper())

st.markdown("### Start an investigation")
questions = get_sample_questions()
sample_options = ["Write your own question"] + [
    f"{item['question_id']} · {item['question'][:115]}" for item in questions[:12]
]
selected_sample = st.selectbox("A question from the benchmark", sample_options, index=0)

if selected_sample != sample_options[0]:
    selected_id = selected_sample.split(" · ", 1)[0]
    selected_question = next(
        (item["question"] for item in questions if item["question_id"] == selected_id),
        "",
    )
    st.session_state["fieldnotes_question"] = selected_question

with st.form("investigation_form", clear_on_submit=False):
    question = st.text_area(
        "Investigation question",
        key="fieldnotes_question",
        height=112,
        placeholder="Example: Which person is connected to both organisations, and what do the separate articles establish?",
    )
    submitted = st.form_submit_button("Investigate", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question before starting an investigation.")
    else:
        try:
            with st.spinner("Searching articles and checking connections…"):
                result = run_investigation(question, system)
            st.session_state["fieldnotes_result"] = result
        except Exception as exc:
            st.error(f"The investigation could not be completed: {exc}")

result = st.session_state.get("fieldnotes_result")
if not result:
    st.markdown(
        """
        <div class="paper-card">
          <div class="small-label">The method</div>
          <h3 style="margin:.45rem 0 .6rem;">Search · connect · verify</h3>
          <p style="color:#776E65; margin:0; line-height:1.7;">
            Fieldnotes starts with the question, searches for relevant passages, reads source articles,
            and follows evidence-backed links. When the corpus cannot establish a connection, the result
            should say so rather than fill the gap with a guess.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

st.markdown('<hr class="rule">', unsafe_allow_html=True)
st.markdown("### Investigation report")

left, right = st.columns([1.8, 1], gap="large")
with left:
    st.markdown('<div class="small-label">Question</div>', unsafe_allow_html=True)
    st.markdown(f"**{result['question']}**")
    st.markdown('<div class="small-label" style="margin-top:1.1rem;">Finding</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(result["answer"])
    if result.get("warning"):
        st.warning(result["warning"])

    st.markdown("#### Sources cited")
    sources = result.get("sources", [])
    if sources:
        for source in sources:
            metadata = source.get("metadata", {})
            source_line = " · ".join(
                str(value) for value in (metadata.get("source"), metadata.get("published_at")) if value
            )
            with st.container(border=True):
                st.markdown(f"**[D:{source['doc_id']}] {source['title']}**")
                if source_line:
                    st.caption(source_line)
                if metadata.get("url", "").startswith(("https://", "http://")):
                    st.markdown(f"[Open original article]({metadata['url']})")
    else:
        st.caption("No source IDs were cited in the final answer. Review the investigation log before relying on it.")

with right:
    st.markdown('<div class="small-label">Investigation ledger</div>', unsafe_allow_html=True)
    st.metric("Agent steps", result.get("steps", 0))
    st.metric("Tool calls", result.get("tool_calls", 0))
    st.metric("Cited documents", len(result.get("citations", [])))
    if result.get("events"):
        with st.expander("View investigation activity", expanded=True):
            for event in result["events"]:
                status = "✓" if event.get("ok") else "!"
                st.markdown(f"**{status} Step {event['step']} · `{event['tool']}`**")
                st.caption(event.get("summary", "Tool completed."))
    if result.get("invalid_citations"):
        st.warning("Some citations were not verified: " + ", ".join(result["invalid_citations"]))

export_payload = {
    "question": result.get("question"),
    "answer": result.get("answer"),
    "sources": result.get("sources", []),
    "events": result.get("events", []),
}
st.download_button(
    "Export investigation · JSON",
    data=json.dumps(export_payload, ensure_ascii=False, indent=2),
    file_name="fieldnotes_investigation.json",
    mime="application/json",
)
