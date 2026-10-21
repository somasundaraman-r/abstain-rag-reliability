
import pytest
from src.evaluation import score_question
from src.retrieval import RetrievalEngine, load_documents


@pytest.fixture
def engine():
    return RetrievalEngine(load_documents())


@pytest.mark.parametrize("method", ["tfidf", "bm25", "hybrid"])
def test_retrieval_returns_results(engine, method):
    results = engine.search(
        "What does RAG provide to a language model?",
        method=method,
        top_k=3
    )

    assert len(results) == 3
    assert all("doc_id" in result for result in results)
    assert all("score" in result for result in results)
    assert all(result["method"] == method for result in results)


@pytest.mark.parametrize("method", ["tfidf", "bm25", "hybrid"])
def test_relevant_document_is_retrieved(engine, method):
    results = engine.search(
        "What does RAG provide to a language model?",
        method=method,
        top_k=3
    )

    assert "D1" in [result["doc_id"] for result in results]


def test_top_k_is_limited_to_corpus_size(engine):
    results = engine.search("retrieval evaluation", top_k=100)
    assert len(results) == len(engine.documents)


def test_empty_query_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("   ")


def test_unknown_method_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("retrieval", method="unknown")


def test_invalid_top_k_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("retrieval", top_k=0)

def test_score_question_supports_multiple_relevant_documents():
    scores = score_question(
        retrieved_ids=["D6", "D4", "D8"],
        relevant_ids=["D6", "D8"],
    )

    assert scores["recall_at_1"] == 0.5
    assert scores["recall_at_3"] == 1.0
    assert scores["reciprocal_rank"] == 1.0


def test_score_question_returns_zero_when_relevant_documents_are_missing():
    scores = score_question(
        retrieved_ids=["D1", "D3", "D5"],
        relevant_ids=["D6", "D8"],
    )

    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_3"] == 0.0
    assert scores["reciprocal_rank"] == 0.0
