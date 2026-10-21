
import json

import pytest

from src.evaluation import load_benchmark, score_question


def test_recall_at_k_supports_multiple_relevant_documents():
    scores = score_question(
        retrieved_ids=["D6", "D4", "D8"],
        relevant_ids=["D6", "D8"],
    )

    assert scores["recall_at_1"] == 0.5
    assert scores["recall_at_3"] == 1.0
    assert scores["reciprocal_rank"] == 1.0


def test_recall_is_zero_when_relevant_documents_are_not_retrieved():
    scores = score_question(
        retrieved_ids=["D1", "D3", "D4"],
        relevant_ids=["D6", "D8"],
    )

    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_3"] == 0.0
    assert scores["reciprocal_rank"] == 0.0


def test_metrics_are_undefined_when_no_relevant_documents_are_labelled():
    scores = score_question(
        retrieved_ids=["D1", "D3", "D4"],
        relevant_ids=[],
    )

    assert scores["recall_at_1"] is None
    assert scores["recall_at_3"] is None
    assert scores["reciprocal_rank"] is None


def write_test_data(tmp_path, questions, documents=None):
    if documents is None:
        documents = [
            {"id": "D1", "title": "Test document", "text": "Test content."}
        ]

    benchmark_path = tmp_path / "benchmark.json"
    documents_path = tmp_path / "documents.json"

    benchmark_path.write_text(
        json.dumps(questions), encoding="utf-8"
    )
    documents_path.write_text(
        json.dumps(documents), encoding="utf-8"
    )

    return benchmark_path, documents_path


def valid_question():
    return {
        "id": "Q1",
        "question": "What does the test document explain?",
        "type": "answerable",
        "relevant_doc_ids": ["D1"],
    }


def test_load_benchmark_accepts_valid_data(tmp_path):
    benchmark_path, documents_path = write_test_data(
        tmp_path, [valid_question()]
    )

    questions = load_benchmark(benchmark_path, documents_path)

    assert len(questions) == 1
    assert questions[0]["relevant_doc_ids"] == ["D1"]


def test_load_benchmark_rejects_unknown_document_id(tmp_path):
    question = valid_question()
    question["relevant_doc_ids"] = ["D999"]

    benchmark_path, documents_path = write_test_data(
        tmp_path, [question]
    )

    with pytest.raises(ValueError, match="Unknown document IDs"):
        load_benchmark(benchmark_path, documents_path)


def test_load_benchmark_rejects_duplicate_question_ids(tmp_path):
    first = valid_question()
    second = valid_question()
    second["question"] = "A different question."

    benchmark_path, documents_path = write_test_data(
        tmp_path, [first, second]
    )

    with pytest.raises(ValueError, match="Duplicate question ID"):
        load_benchmark(benchmark_path, documents_path)


def test_load_benchmark_rejects_inconsistent_unanswerable_labels(tmp_path):
    question = valid_question()
    question["type"] = "unanswerable"
    question["relevant_doc_ids"] = ["D1"]

    benchmark_path, documents_path = write_test_data(
        tmp_path, [question]
    )

    with pytest.raises(
        ValueError, match="must have no relevant labels"
    ):
        load_benchmark(benchmark_path, documents_path)
