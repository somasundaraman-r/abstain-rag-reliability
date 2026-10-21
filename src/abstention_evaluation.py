
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.abstention import decide_answer
from src.evaluation import load_benchmark
from src.retrieval import RetrievalEngine


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

METHODS = ("tfidf", "bm25", "hybrid")
THRESHOLDS = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.9, 1.0)


def classify_outcome(question_type, answered, top_doc_id, relevant_ids):
    """
    Classify the decision using benchmark relevance labels.

    These labels measure retrieval relevance and abstention behavior,
    not semantic entailment or factual answer correctness.
    """
    if question_type == "unanswerable":
        return "false_acceptance" if answered else "correct_abstention"

    if question_type != "answerable":
        return "excluded_question_type"

    top_is_relevant = top_doc_id in relevant_ids

    if answered and top_is_relevant:
        return "correct_answer"

    if answered and not top_is_relevant:
        return "false_acceptance"

    if not answered and top_is_relevant:
        return "false_abstention"

    return "retrieval_failure_abstained"


def evaluate_abstention(engine=None, benchmark=None):
    """Evaluate abstention decisions across retrieval methods and thresholds."""
    engine = engine or RetrievalEngine()
    benchmark = benchmark if benchmark is not None else load_benchmark()
    rows = []

    for question in benchmark:
        # Ambiguous questions are reported separately. We do not force
        # a binary correctness label onto questions with broad intent.
        if question["type"] == "ambiguous":
            continue

        for method in METHODS:
            results = engine.search(
                question["question"],
                method=method,
                top_k=3,
            )

            for threshold in THRESHOLDS:
                decision = decide_answer(
                    question["question"],
                    results,
                    threshold=threshold,
                )

                answered = decision["decision"] == "answer"
                relevant_ids = set(question["relevant_doc_ids"])
                top_doc_id = results[0]["doc_id"] if results else ""

                outcome = classify_outcome(
                    question_type=question["type"],
                    answered=answered,
                    top_doc_id=top_doc_id,
                    relevant_ids=relevant_ids,
                )

                correct = outcome in {
                    "correct_answer",
                    "correct_abstention",
                }

                rows.append({
                    "question_id": question["id"],
                    "question_type": question["type"],
                    "method": method,
                    "threshold": threshold,
                    "decision": decision["decision"],
                    "evidence_score": round(
                        decision["evidence_score"], 4
                    ),
                    "top_doc_id": top_doc_id,
                    "relevant_doc_ids": "|".join(
                        question["relevant_doc_ids"]
                    ),
                    "decision_success_proxy": int(correct),
                    "outcome": outcome,
                })

    return rows


def summarize(rows):
    """Calculate coverage, selective accuracy, and selective risk."""
    summaries = []

    groups = sorted({
        (row["method"], row["threshold"])
        for row in rows
    })

    for method, threshold in groups:
        subset = [
            row for row in rows
            if row["method"] == method
            and row["threshold"] == threshold
        ]

        answered_rows = [
            row for row in subset
            if row["decision"] == "answer"
        ]

        correct_answered = sum(
            row["decision_success_proxy"] == 1
            for row in answered_rows
        )

        total = len(subset)
        answered = len(answered_rows)

        summaries.append({
            "method": method,
            "threshold": threshold,
            "evaluated_questions": total,
            "answered": answered,
            "abstained": total - answered,
            "coverage": answered / total if total else 0.0,
            "selective_accuracy": (
                correct_answered / answered if answered else None
            ),
            "selective_risk": (
                1.0 - correct_answered / answered
                if answered else None
            ),
        })

    return summaries


def build_outcome_summary(rows):
    """Count each outcome for every retrieval method and threshold."""
    outcome_counts = {}

    for row in rows:
        key = (
            row["method"],
            row["threshold"],
            row["outcome"],
        )
        outcome_counts[key] = outcome_counts.get(key, 0) + 1

    return [
        {
            "method": method,
            "threshold": threshold,
            "outcome": outcome,
            "count": count,
        }
        for (method, threshold, outcome), count
        in sorted(outcome_counts.items())
    ]


def save_csv(path, rows):
    """Write a list of dictionaries to CSV."""
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_risk_coverage(summaries):
    """Save a risk–coverage plot for all retrieval methods."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in METHODS:
        points = [
            item for item in summaries
            if item["method"] == method
            and item["selective_risk"] is not None
        ]
        points.sort(key=lambda item: item["coverage"])

        ax.plot(
            [item["coverage"] for item in points],
            [item["selective_risk"] for item in points],
            marker="o",
            label=method.upper(),
        )

    ax.set_xlabel("Coverage (fraction of questions answered)")
    ax.set_ylabel("Selective risk (error fraction among answered)")
    ax.set_title("Risk–Coverage Trade-off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = RESULTS_DIR / "risk_coverage.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return output_path


def diagnose_method_agreement(rows):
    """Compare top-document choices and evidence scores across methods."""
    by_question_threshold = {}

    for row in rows:
        key = (row["question_id"], row["threshold"])
        by_question_threshold.setdefault(key, {})[row["method"]] = row

    comparable = [
        methods
        for methods in by_question_threshold.values()
        if all(method in methods for method in METHODS)
    ]

    if not comparable:
        print("No comparable question-threshold groups found.")
        return

    same_top_doc = sum(
        len({
            methods[method]["top_doc_id"]
            for method in METHODS
        }) == 1
        for methods in comparable
    )

    same_score = sum(
        len({
            methods[method]["evidence_score"]
            for method in METHODS
        }) == 1
        for methods in comparable
    )

    total = len(comparable)

    print("\nRetrieval-method agreement diagnostics:")
    print(
        f"  Same top document: {same_top_doc}/{total} "
        f"({same_top_doc / total:.1%})"
    )
    print(
        f"  Same evidence score: {same_score}/{total} "
        f"({same_score / total:.1%})"
    )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = load_benchmark()
    rows = evaluate_abstention(benchmark=benchmark)
    summaries = summarize(rows)
    outcome_summary = build_outcome_summary(rows)

    diagnose_method_agreement(rows)

    question_counts = {}
    for question in benchmark:
        question_type = question["type"]
        question_counts[question_type] = (
            question_counts.get(question_type, 0) + 1
        )

    save_csv(
        RESULTS_DIR / "abstention_per_question.csv",
        rows,
    )
    save_csv(
        RESULTS_DIR / "abstention_summary.csv",
        summaries,
    )
    save_csv(
        RESULTS_DIR / "abstention_outcome_summary.csv",
        outcome_summary,
    )

    plot_path = plot_risk_coverage(summaries)

    report = {
        "benchmark_question_counts": question_counts,
        "evaluated_binary_questions": sum(
            count
            for kind, count in question_counts.items()
            if kind in {"answerable", "unanswerable"}
        ),
        "excluded_ambiguous_questions": question_counts.get(
            "ambiguous", 0
        ),
        "correctness_definition": (
            "For answerable questions, an answer is counted as correct "
            "only if the top retrieved document is labelled relevant. "
            "For unanswerable questions, abstention is counted as correct. "
            "This is a retrieval-relevance proxy, not semantic answer "
            "verification or factuality measurement."
        ),
        "outcome_definitions": {
            "correct_answer": (
                "An answerable question was answered and its top "
                "retrieved document was labelled relevant."
            ),
            "false_acceptance": (
                "The system answered an unanswerable question or "
                "answered an answerable question with a top document "
                "not labelled relevant."
            ),
            "correct_abstention": (
                "The system abstained on an unanswerable question."
            ),
            "false_abstention": (
                "The system abstained even though its top retrieved "
                "document was labelled relevant."
            ),
            "retrieval_failure_abstained": (
                "The system abstained and its top retrieved document "
                "was not labelled relevant."
            ),
        },
        "score_limitation": (
            "Evidence coverage is lexical overlap, not a calibrated "
            "probability of correctness or proof of entailment."
        ),
        "summary": summaries,
        "outcome_summary": outcome_summary,
    }

    report_path = RESULTS_DIR / "abstention_metrics.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nUnique benchmark question counts:")
    for kind, count in sorted(question_counts.items()):
        print(f"  {kind}: {count}")

    print("\nSelected threshold results:")
    for method in METHODS:
        candidates = [
            item for item in summaries
            if item["method"] == method
            and item["threshold"] in (0.25, 0.45, 0.65, 0.9)
        ]

        print(f"\n{method.upper()}")
        for item in candidates:
            accuracy = item["selective_accuracy"]
            accuracy_text = (
                f"{accuracy:.3f}"
                if accuracy is not None
                else "N/A"
            )

            print(
                f"  threshold={item['threshold']:.2f} | "
                f"coverage={item['coverage']:.3f} | "
                f"selective_accuracy={accuracy_text} | "
                f"answered={item['answered']}/"
                f"{item['evaluated_questions']}"
            )

    print("\nGenerated:")
    print(RESULTS_DIR / "abstention_per_question.csv")
    print(RESULTS_DIR / "abstention_summary.csv")
    print(RESULTS_DIR / "abstention_outcome_summary.csv")
    print(report_path)
    print(plot_path)


if __name__ == "__main__":
    main()
