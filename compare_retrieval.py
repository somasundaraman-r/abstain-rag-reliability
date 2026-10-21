
import json
from pathlib import Path

from src.evaluation import load_benchmark
from src.retrieval import RetrievalEngine

ROOT = Path(__file__).resolve().parent
engine = RetrievalEngine()
benchmark = load_benchmark()

methods = ("tfidf", "bm25", "hybrid")
top1_agreements = 0
score_agreements = 0
total = 0

print("\nRETRIEVAL METHOD COMPARISON\n")

for question in benchmark:
    rankings = {
        method: engine.search(
            question["question"],
            method=method,
            top_k=3,
        )
        for method in methods
    }

    top_ids = {
        method: results[0]["doc_id"]
        for method, results in rankings.items()
    }

    top_scores = {
        method: results[0]["score"]
        for method, results in rankings.items()
    }

    same_top = len(set(top_ids.values())) == 1
    same_score = max(top_scores.values()) - min(top_scores.values()) < 1e-12

    top1_agreements += int(same_top)
    score_agreements += int(same_score)
    total += 1

    print(f'{question["id"]}: {question["question"]}')
    for method in methods:
        first = rankings[method][0]
        top_three = ", ".join(
            item["doc_id"] for item in rankings[method]
        )
        print(
            f"  {method:6} | top={first['doc_id']:3} "
            f"| score={first['score']:.6f} "
            f"| top 3: {top_three}"
        )
    print()

print("SUMMARY")
print(f"Questions compared: {total}")
print(f"Same top document across all methods: {top1_agreements}/{total}")
print(f"Same numerical top score across methods: {score_agreements}/{total}")
