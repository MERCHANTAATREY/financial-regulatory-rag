import json
import sys
from pathlib import Path
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "core"))

from retriever import HybridRetriever
from generator import CitationGenerator

st.set_page_config(
    page_title="RBI Regulatory RAG Assistant",
    page_icon="🏦",
    layout="wide",
)

@st.cache_resource
def load_pipeline():
    return HybridRetriever(), CitationGenerator()

retriever, generator = load_pipeline()

st.title("🏦 Financial & Regulatory Compliance RAG")
st.caption("Hybrid Retrieval (Qdrant Vector + BM25 + RRF) • Gemini Structured Citations • Hallucination Guardrails")

with st.sidebar:
    st.header("📊 Evaluation Benchmarks")
    eval_file = Path("evals/results.json")
    if eval_file.exists():
        data = json.loads(eval_file.read_text(encoding="utf-8"))
        st.metric("Retrieval Hit Rate", f"{data['retrieval_hit_rate_pct']}%")
        st.metric("Guardrail Accuracy", f"{data['guardrail_and_grounding_accuracy_pct']}%")
        st.metric("Avg Latency", f"{data['avg_latency_ms']} ms")
    st.divider()
    st.subheader("📚 Indexed RBI Documents")
    st.markdown("- `rbi_digital_lending.pdf`\n- `rbi_kyc_directions.pdf`\n- `rbi_it_governance.pdf`")
    top_k = st.slider("Top-K Chunks Retrieved", min_value=2, max_value=6, value=4)

sample_questions = [
    "What is the rule regarding automatic increase in credit limit in digital lending?",
    "Must borrowers be given an explicit cooling-off or look-up period to exit digital loans?",
    "What are the responsibilities of the Board under RBI IT Governance guidelines?",
    "What is the RBI repo rate forecast for 2029 and Bitcoin tax slab? (Out-of-Scope Test)",
]

selected_sample = st.selectbox("Try a sample compliance query or type your own below:", [""] + sample_questions)
user_query = st.text_input("Ask a question about RBI regulations:", value=selected_sample)

if st.button("Analyze & Cite", type="primary") and user_query.strip():
    with st.spinner("Running Hybrid Search & Verifying Citations..."):
        chunks = retriever.search(user_query, top_k=top_k)
        result = generator.generate(user_query, chunks)

    col1, col2, col3 = st.columns(3)
    col1.metric("Grounded in Docs", "✅ Yes" if result["is_grounded"] else "🛡️ Refused (Out-of-Scope)")
    col2.metric("Confidence", result["confidence"])
    col3.metric("Latency", f"{result['latency_ms']} ms")

    st.subheader("Answer")
    if result["is_grounded"]:
        st.success(result["answer"])
    else:
        st.warning(result["answer"])

    if result["citations"]:
        st.subheader("📌 Verified Page Citations")
        for cit in result["citations"]:
            st.info(f"**{cit['source']} — Page {cit['page']}**\n\n> *\"{cit['quote']}\"*")

    with st.expander("🔍 Inspect Retrieved Context Chunks (RRF Ranked)"):
        for i, chunk in enumerate(chunks, 1):
            st.markdown(f"**[{i}] {chunk['source']} (Page {chunk['page']})** — RRF Score: `{chunk['score']}`")
            st.text(chunk["text"])
            st.divider()
