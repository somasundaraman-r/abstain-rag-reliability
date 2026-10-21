
import streamlit as st

from src.abstention import decide_answer
from src.retrieval import RetrievalEngine


st.set_page_config(
    page_title="AbstainRAG",
    page_icon="🔎",
    layout="wide",
)

st.title("AbstainRAG")
st.subheader("Evidence-aware retrieval and selective question answering")

st.write(
    "Explore how retrieval methods and lexical evidence thresholds affect "
    "whether a question-answering system responds or abstains. "
    "Scores are heuristics, not probabilities of factual correctness."
)

@st.cache_resource
def load_engine():
    return RetrievalEngine()


engine = load_engine()

with st.sidebar:
    st.header("Experiment settings")

    method = st.selectbox(
        "Retrieval method",
        ["hybrid", "bm25", "tfidf"],
        format_func=lambda value: {
            "hybrid": "Hybrid (Reciprocal Rank Fusion)",
            "bm25": "BM25",
            "tfidf": "TF-IDF",
        }[value],
    )

    top_k = st.slider("Documents to retrieve", 1, 8, 3)
    threshold = st.slider(
        "Evidence coverage threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05,
    )

question = st.text_input(
    "Ask a question about the document collection",
    placeholder="What does Recall at k measure?",
)

if st.button("Evaluate question", type="primary"):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        try:
            results = engine.search(
                question,
                method=method,
                top_k=top_k,
            )
            decision = decide_answer(
                question,
                results,
                threshold=threshold,
            )

            st.divider()
            left, right = st.columns(2)

            with left:
                st.metric("Decision", decision["decision"].upper())
                st.metric(
                    "Lexical evidence coverage",
                    f"{decision['evidence_score']:.1%}",
                )

            with right:
                st.metric("Retrieval method", method.upper())
                st.metric("Documents retrieved", len(results))

            if decision["decision"] == "answer":
                st.success(
                    "Evidence threshold met. Review the retrieved passages "
                    "before relying on an answer."
                )
                st.write(
                    "**Evidence-based response:** The retrieved material "
                    "below is the available evidence. This demo does not "
                    "generate a natural-language answer or verify entailment."
                )
            else:
                st.warning(
                    "Abstain: the top passage did not meet the configured "
                    "lexical evidence threshold."
                )

            st.caption(decision["reason"])
            st.subheader("Retrieved evidence")

            for rank, result in enumerate(results, start=1):
                with st.expander(
                    f"{rank}. {result['title']} — {result['doc_id']}",
                    expanded=(rank == 1),
                ):
                    st.write(result["text"])
                    st.caption(
                        f"Retrieval score: {result['score']:.5f} "
                        f"| Method: {result['method']}"
                    )

        except ValueError as error:
            st.error(str(error))

st.divider()
st.caption(
    "Research prototype. Lexical overlap is not proof of factual support. "
    "The benchmark is small and results should not be generalized."
)