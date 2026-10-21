# AbstainRAG: Measuring Evidence Reliability in Retrieval-Augmented Question Answering

## Overview

AbstainRAG is an experimental framework for investigating when a retrieval-augmented question-answering (RAG) system should answer and when it should abstain because the retrieved evidence may be insufficient.

The project compares TF-IDF, BM25, and hybrid retrieval, then evaluates a selective-answering policy based on lexical evidence coverage, configurable thresholds, and a numerical-evidence guard.

The central question is not simply whether a system can retrieve a relevant passage, but whether its evidence-scoring policy can make useful answer-versus-abstain decisions without overstating the reliability of the available evidence.

**Project status:** Research prototype with automated tests, benchmark evaluation, saved experiment results, and a risk-coverage analysis.

## Research Questions

1. How do TF-IDF, BM25, and hybrid retrieval compare on a small, controlled benchmark?
2. How does the evidence threshold affect answer coverage and selective risk?
3. Can a numerical-evidence guard prevent answering questions that require numerical evidence when the retrieved passage contains no explicit number?
4. What are the limitations of using lexical overlap and document relevance as proxies for evidence reliability?

## System Design

The system follows four stages:

1. **Retrieval:** Rank candidate documents using TF-IDF, BM25, or reciprocal-rank-fusion hybrid retrieval.
2. **Evidence scoring:** Estimate lexical coverage of the question's content terms in the top retrieved passage.
3. **Selective decision:** Answer when the score satisfies the configured threshold, subject to a numerical-evidence guard; otherwise abstain.
4. **Evaluation:** Measure retrieval performance and compare coverage, selective accuracy, selective risk, and decision outcomes across thresholds.

The evidence score is a heuristic, not a calibrated probability. The numerical guard checks for the presence of a numeric value; it does not establish that the value answers the question, uses the correct units, or is factually supported.

The current prototype does not generate natural-language answers or perform semantic entailment verification.

## Evaluation Results

### Retrieval benchmark

The benchmark contains 36 questions: 24 answerable, 10 unanswerable, and 2 ambiguous. Retrieval metrics are calculated on the 26 questions with annotated relevant documents; ambiguous questions are reported separately, and unanswerable questions are excluded from retrieval recall calculations.

| Method | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| TF-IDF | 0.712 | 0.885 | 0.840 |
| BM25 | 0.673 | 0.923 | 0.827 |
| Hybrid | 0.673 | 0.923 | 0.827 |

TF-IDF achieved the highest Recall@1 and MRR, while BM25 and hybrid retrieval achieved higher Recall@3. No method dominated across all reported metrics. Hybrid retrieval matched BM25 on this benchmark rather than demonstrating a measurable improvement.

### Selective answering

The abstention evaluation uses 34 non-ambiguous questions: 24 answerable and 10 unanswerable. At an evidence threshold of 0.45, the methods produced the following results:

| Method | Answer coverage | Selective accuracy | Questions answered |
|---|---:|---:|---:|
| TF-IDF | 0.382 | 0.846 | 13/34 |
| BM25 | 0.382 | 0.846 | 13/34 |
| Hybrid | 0.382 | 0.846 | 13/34 |

At a threshold of 0.25, coverage was 0.618 and selective accuracy was 0.762, with 21 of 34 questions answered. Increasing the threshold reduced coverage while increasing selective accuracy on this benchmark.

The numerical-evidence guard reduced false acceptances at the 0.25 threshold from six to five, while increasing correct abstentions from eight to nine. These findings are specific to the current benchmark and decision rules.

### Limitations

- The benchmark is small and manually constructed; the results do not establish generalization to external datasets.
- Evidence coverage is a lexical heuristic, not a calibrated confidence estimate.
- The numerical guard checks for a numeric value, not whether the value correctly answers the question or uses appropriate units.
- Evaluation labels measure retrieval relevance and decision outcomes; they do not independently verify the semantic correctness of generated answers.
- The prototype does not generate natural-language answers or perform semantic entailment verification.

## Reproducibility

Run the tests:

```bash
python -m pytest -q
```

Evaluate retrieval:

```bash
python -m src.evaluation
```

Evaluate selective answering across thresholds:

```bash
python -m src.abstention_evaluation
```

Launch the interactive application:

```bash
streamlit run src/app.py
```

Experiment outputs are saved in `results/`, including per-question CSV files, summary metrics, JSON results, and a risk-coverage plot.