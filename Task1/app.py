import streamlit as st
import config
import generator
import ingest
from retriever import Retriever

st.set_page_config(page_title="Evidence-Based AI Research Assistant", page_icon="🔎", layout="wide")

@st.cache_resource(show_spinner="Building the index (the first run loads the embedding model)...")
def load_system():
    docs = ingest.load_documents()
    retriever = Retriever(ingest.make_chunks(docs))
    return retriever, {d["doc_id"]: d for d in docs}, ingest.load_benchmark()

def md_safe(text):
    """Streamlit treats $...$ as math, which would garble amounts like $1.36 billion."""
    return text.replace("$", "\\$")


retriever, documents, benchmark = load_system()

#SIDEBAR
with st.sidebar:
    st.header("Settings")
    mode_label = st.radio(
        "Retrieval mode",
        ["Hybrid (semantic + BM25)", "Vector (semantic only)"],
        index=0 if config.SEARCH_MODE == "hybrid" else 1,
    )
    mode = "hybrid" if mode_label.startswith("Hybrid") else "vector"
    top_k = st.slider("Passages retrieved (top-k)", 1, 10, config.TOP_K)
    st.caption(f"Embeddings: {config.EMBED_MODEL.split('/')[-1]} (local)")
    st.caption(f"LLM: {config.LLM_MODEL}")
    if not config.LLM_API_KEY:
        st.error("LLM_API_KEY is not set. Stop the app, set it in the terminal, and start it again.")

st.title("🔎 Evidence-Based AI Research Assistant")
st.caption("Answers come only from a corpus of 25 summaries of ICIJ reporting on the Panama Papers. "
           "Every claim should cite a retrieved passage, and the assistant should say when the evidence is insufficient.")

#QUESTION BOX
examples = ["(write your own question)"] + [f"{q['question_id']}: {q['question']}" for q in benchmark]
chosen = st.selectbox("Or pick a benchmark question", examples)
start_text = "" if chosen == examples[0] else chosen.split(": ", 1)[1]
question = st.text_input("Your question", value=start_text, placeholder="e.g. What is the Panama Papers investigation?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        try:
            with st.spinner("Retrieving evidence and generating an answer..."):
                st.session_state["result"] = generator.answer_question(question, retriever, top_k, mode)
        except (RuntimeError, ValueError) as e:
            st.session_state.pop("result", None)
            st.error(str(e))

#RESULT
result = st.session_state.get("result")
if result:
    st.subheader("Answer")
    if result["abstained"]:
        st.warning("The assistant found insufficient evidence in the corpus.")
    elif result["clarification"]:
        st.info("The assistant needs a clarification.")
    st.markdown(md_safe(result["answer"]))
    if result["warning"]:
        st.caption("⚠️ " + result["warning"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Evidence strength", result["strength"])
    col2.metric("Best passage similarity", f"{result['top_score']:.2f}")
    col3.metric("Passages used / cited", f"{len(result['hits'])} / {len(result['cited'])}")
    st.caption("Evidence strength shows how close the retrieved passages are to the question. "
               "It does not guarantee the answer is correct.")

    st.subheader("Retrieved evidence")
    for hit in result["hits"]:
        cited = hit["rank"] in result["cited"]
        title = (f"[S{hit['rank']}] {hit['title']}  ·  {hit['doc_id']}  ·  {hit['date']}  ·  "
                 f"similarity {hit['score']:.2f}" + ("  ·  ✅ cited" if cited else ""))
        with st.expander(title, expanded=cited):
            st.markdown(md_safe(hit["text"]))
            st.caption("Sources: " + "  |  ".join(hit["urls"]))

    st.subheader("Source documents")
    shown = []
    for hit in result["hits"]:
        if hit["doc_id"] in shown:
            continue
        shown.append(hit["doc_id"])
        doc = documents[hit["doc_id"]]
        with st.expander(f"{doc['title']} ({doc['doc_id']}, {doc['date']})"):
            st.markdown(md_safe(doc["body"]))
            for url in doc["urls"]:
                st.markdown(f"- [{url}]({url})")