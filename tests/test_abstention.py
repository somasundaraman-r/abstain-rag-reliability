
import pytest
from src.abstention_evaluation import classify_outcome
from src.abstention import decide_answer, evidence_coverage


def sample_result():
    return {
        "doc_id": "D1",
        "title": "RAG and Evidence",
        "text": "Retrieval augmented generation supplies retrieved passages as context to a language model."
    }


def test_matching_terms_increase_evidence_coverage():
    score = evidence_coverage(
        "retrieval passages language model",
        sample_result()
    )
    assert score == 1.0


def test_unrelated_query_has_zero_coverage():
    score = evidence_coverage(
        "quantum telescope volcano",
        sample_result()
    )
    assert score == 0.0


def test_low_coverage_causes_abstention():
    decision = decide_answer(
        "quantum telescope volcano",
        [sample_result()],
        threshold=0.45
    )
    assert decision["decision"] == "abstain"


def test_high_coverage_meets_threshold():
    decision = decide_answer(
        "retrieval passages language model",
        [sample_result()],
        threshold=0.45
    )
    assert decision["decision"] == "answer"


def test_no_results_causes_abstention():
    decision = decide_answer("retrieval evaluation", [])
    assert decision["decision"] == "abstain"


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        decide_answer("retrieval", [sample_result()], threshold=1.5)

def test_correct_answer():
    assert classify_outcome(
        "answerable", True, "D1", {"D1"}
    ) == "correct_answer"


def test_false_acceptance_for_wrong_document():
    assert classify_outcome(
        "answerable", True, "D2", {"D1"}
    ) == "false_acceptance"


def test_false_abstention():
    assert classify_outcome(
        "answerable", False, "D1", {"D1"}
    ) == "false_abstention"


def test_retrieval_failure_followed_by_abstention():
    assert classify_outcome(
        "answerable", False, "D2", {"D1"}
    ) == "retrieval_failure_abstained"


def test_correct_abstention():
    assert classify_outcome(
        "unanswerable", False, "D1", set()
    ) == "correct_abstention"


def test_false_acceptance_for_unanswerable_question():
    assert classify_outcome(
        "unanswerable", True, "D1", set()
    ) == "false_acceptance"

def test_zero_coverage_abstains_even_at_zero_threshold():
    decision = decide_answer(
        "quantum telescope volcano",
        [sample_result()],
        threshold=0.0,
    )

    assert decision["evidence_score"] == 0.0
    assert decision["decision"] == "abstain"


def test_relevant_document_can_fall_below_lexical_threshold():
    relevant_result = {
        "doc_id": "D3",
        "title": "BM25 Ranking",
        "text": (
            "BM25 considers query-term frequency, "
            "collection-wide term frequency, and document length."
        ),
    }

    decision = decide_answer(
        "Besides matching query terms, what document characteristic "
        "does BM25 take into account?",
        [relevant_result],
        threshold=0.25,
    )

    assert decision["evidence_score"] < 0.25
    assert decision["decision"] == "abstain"

def test_numeric_answer_request_is_distinguished_from_parameter_concept():
    from src.abstention import requires_numeric_evidence

    assert requires_numeric_evidence(
        "How many percentage points did hybrid retrieval improve Recall at 3?"
    )

    assert requires_numeric_evidence(
        "What exact average response latency did this system achieve?"
    )

    assert not requires_numeric_evidence(
        "Which BM25 parameters are commonly used?"
    )


def test_numeric_evidence_does_not_mistake_parameter_names_for_values():
    from src.abstention import contains_numeric_evidence

    passage = {
        "title": "BM25 Ranking",
        "text": "Its parameters commonly include k1 and b."
    }

    assert not contains_numeric_evidence(passage)

    passage_with_value = {
        "title": "Measured latency",
        "text": "The measured average latency was 42 milliseconds."
    }

    assert contains_numeric_evidence(passage_with_value)
