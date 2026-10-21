
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.retrieval import RetrievalEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark.json"
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents.json"
RESULTS_DIR = PROJECT_ROOT / "results"

METHODS = ("tfidf", "bm25", "hybrid")
K_VALUES = (1, 3)

def load_benchmark(path=BENCHMARK_PATH, documents_path=DOCUMENTS_PATH):
    with Path(path).open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Benchmark must be a non-empty JSON list.")

    with Path(documents_path).open("r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, list) or not documents:
        raise ValueError("Documents must be a non-empty JSON list.")

    document_ids = [doc.get("id") for doc in documents]
    if (
        any(not isinstance(doc_id, str) or not doc_id for doc_id in document_ids)
        or len(document_ids) != len(set(document_ids))
    ):
        raise ValueError("Documents must have unique, non-empty string IDs.")

    valid_document_ids = set(document_ids)
    seen_question_ids = set()
    required = {"id", "question", "type", "relevant_doc_ids"}
    valid_types = {"answerable", "unanswerable", "ambiguous"}

    for item in questions:
        if not isinstance(item, dict):
            raise ValueError(f"Each benchmark item must be an object: {item}")

        if not required.issubset(item):
            raise ValueError(f"Benchmark question has missing fields: {item}")

        question_id = item["id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Each question must have a non-empty string ID.")

        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")
        seen_question_ids.add(question_id)

        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(f"Question {question_id} must have non-empty text.")

        if item["type"] not in valid_types:
            raise ValueError(
                f"Invalid question type for {question_id}: {item['type']}"
            )

        relevant_ids = item["relevant_doc_ids"]
        if not isinstance(relevant_ids, list):
            raise ValueError(
                f"relevant_doc_ids must be a list for question {question_id}."
            )

        if any(
            not isinstance(doc_id, str) or not doc_id
            for doc_id in relevant_ids
        ):
            raise ValueError(
                f"Relevant document IDs must be non-empty strings for {question_id}."
            )

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Duplicate relevant document IDs for question {question_id}."
            )

        unknown_ids = set(relevant_ids) - valid_document_ids
        if unknown_ids:
            raise ValueError(
                f"Unknown document IDs for question {question_id}: "
                f"{sorted(unknown_ids)}"
            )

        if item["type"] == "unanswerable" and relevant_ids:
            raise ValueError(
                f"Unanswerable question {question_id} must have no relevant labels."
            )

        if item["type"] in {"answerable", "ambiguous"} and not relevant_ids:
            raise ValueError(
                f"{item['type'].capitalize()} question {question_id} "
                "must have at least one relevant document."
            )

    return questions


def score_question(retrieved_ids, relevant_ids, k_values=K_VALUES):
    """Compute retrieval metrics for one question."""
    relevant = set(relevant_ids)

    if not relevant:
        return {
            **{f"recall_at_{k}": None for k in k_values},
            "reciprocal_rank": None,
        }

    scores = {}
    for k in k_values:
        top_ids = retrieved_ids[:k]
        scores[f"recall_at_{k}"] = (
            len(set(top_ids) & relevant) / len(relevant)
        )

    first_relevant_rank = next(
        (
            rank
            for rank, doc_id in enumerate(retrieved_ids, start=1)
            if doc_id in relevant
        ),
        None,
    )

    scores["reciprocal_rank"] = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return scores


def evaluate(engine=None, benchmark=None, top_k=3):
    engine = engine or RetrievalEngine()
    benchmark = benchmark if benchmark is not None else load_benchmark()

    rows = []

    for question in benchmark:
        relevant_ids = question["relevant_doc_ids"]

        for method in METHODS:
            results = engine.search(
                question["question"],
                method=method,
                top_k=top_k,
            )
            retrieved_ids = [item["doc_id"] for item in results]

            # Unanswerable questions have no labelled relevant document.
            # Do not assign them zero recall: retrieval recall is undefined.
            if question["type"] == "unanswerable":
                metrics = score_question(retrieved_ids, [])
            else:
                metrics = score_question(retrieved_ids, relevant_ids)

            rows.append({
                "question_id": question["id"],
                "question_type": question["type"],
                "method": method,
                "question": question["question"],
                "relevant_doc_ids": "|".join(relevant_ids),
                "retrieved_doc_ids": "|".join(retrieved_ids),
                **metrics,
            })

    return rows

def aggregate_results(rows):
    grouped = defaultdict(list)

    for row in rows:
        # Only questions with labelled relevant documents contribute
        # to retrieval metrics.
        if row["reciprocal_rank"] is not None:
            grouped[(row["method"], row["question_type"])].append(row)
            grouped[(row["method"], "all_relevant_questions")].append(row)

    summaries = []

    for (method, question_type), items in sorted(grouped.items()):
        summary = {
            "method": method,
            "question_type": question_type,
            "question_count": len(items),
            "mrr": sum(r["reciprocal_rank"] for r in items) / len(items),
        }

        for k in K_VALUES:
            key = f"recall_at_{k}"
            summary[key] = sum(r[key] for r in items) / len(items)

        summaries.append(summary)

    # Count each benchmark question once, not once per retrieval method.
    counts = defaultdict(int)
    seen_questions = set()

    for row in rows:
        question_id = row["question_id"]
        if question_id not in seen_questions:
            counts[row["question_type"]] += 1
            seen_questions.add(question_id)

    return summaries, dict(counts)


def save_results(rows, summaries, question_counts):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "retrieval_per_question.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "benchmark_question_counts": question_counts,
        "metrics_note": (
            "Recall@k and MRR are averaged per question over questions with "
            "labelled relevant documents. Unanswerable questions are excluded "
            "because retrieval recall is undefined when no relevant document "
            "is labelled. Results describe this small development benchmark."
        ),
        "summary": summaries,
    }

    json_path = RESULTS_DIR / "retrieval_metrics.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return csv_path, json_path


def main():
    benchmark = load_benchmark()
    rows = evaluate(benchmark=benchmark)
    summaries, question_counts = aggregate_results(rows)
    csv_path, json_path = save_results(rows, summaries, question_counts)

    print("\nBenchmark question counts:")
    for question_type, count in sorted(question_counts.items()):
        print(f"  {question_type}: {count}")

    print("\nRetrieval metrics:")
    for item in summaries:
        print(
            f"{item['method']:6} | "
            f"{item['question_type']:24} | "
            f"n={item['question_count']:2} | "
            f"Recall@1={item['recall_at_1']:.3f} | "
            f"Recall@3={item['recall_at_3']:.3f} | "
            f"MRR={item['mrr']:.3f}"
        )

    print(f"\nPer-question results: {csv_path}")
    print(f"Summary report:      {json_path}")


if __name__ == "__main__":
    main()
