
import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by",
    "does", "do", "for", "from", "how", "i", "in", "is", "it",
    "of", "on", "or", "the", "this", "to", "was", "what",
    "when", "where", "which", "who", "why", "will", "with"
}


def content_terms(text):
    """Return unique, meaningful lowercase terms."""
    tokens = re.findall(r"\b[a-z0-9]+(?:['’-][a-z0-9]+)*\b", text.lower())
    return {token for token in tokens if token not in STOPWORDS}

def requires_numeric_evidence(query):
    """Detect questions requesting a numerical result or measurement."""
    query_lower = query.lower()

    numeric_request_patterns = (
        r"\bhow many\b",
        r"\bhow much\b",
        r"\bwhat exact\b",
        r"\bwhat numerical\b",
        r"\bwhat numeric\b",
        r"\bwhat percentage\b",
        r"\bhow many percentage points\b",
        r"\bwhat (?:average|mean|median) "
        r"(?:response )?(?:latency|error rate|accuracy|score)\b",
        r"\bwhat (?:accuracy|error rate|latency|threshold) "
        r"(?:will|did|does|was|is|has)\b",
        r"\b\d+(?:\.\d+)?\s*%",
        r"\b\d+\s+(?:simultaneous requests|questions|milliseconds)\b",
    )

    return any(
        re.search(pattern, query_lower)
        for pattern in numeric_request_patterns
    )


def contains_numeric_evidence(result):
    """Check for explicit numeric values, not parameter names like k1."""
    evidence_text = (
        f"{result.get('title', '')} {result.get('text', '')}"
    )

    # Match standalone integers, decimals, percentages, and comma-grouped
    # values. Letters immediately adjacent to a number are excluded so
    # identifiers such as k1 are not mistaken for numeric measurements.
    numeric_value_pattern = (
        r"(?<![A-Za-z0-9_])"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?%?"
        r"(?![A-Za-z0-9_])"
    )

    return bool(re.search(numeric_value_pattern, evidence_text))

def evidence_coverage(query, result):
    """
    Fraction of query content terms found in the retrieved passage.

    This is a lexical heuristic, not a calibrated confidence probability
    or proof that the passage entails an answer.
    """
    query_terms = content_terms(query)

    if not query_terms:
        return 0.0

    evidence_text = f"{result.get('title', '')} {result.get('text', '')}"
    evidence_terms = content_terms(evidence_text)

    return len(query_terms & evidence_terms) / len(query_terms)



def decide_answer(query, results, threshold=0.45):
    """
    Decide whether to present retrieved evidence or abstain.

    Uses lexical evidence coverage and an additional guard for questions
    explicitly requesting numerical results. The score is not a calibrated
    probability or proof that the passage entails an answer.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    if not results:
        return {
            "decision": "abstain",
            "evidence_score": 0.0,
            "sources": [],
            "reason": "No retrieved evidence was available."
        }

    best_result = results[0]
    score = evidence_coverage(query, best_result)

    if requires_numeric_evidence(query) and not contains_numeric_evidence(
        best_result
    ):
        return {
            "decision": "abstain",
            "evidence_score": score,
            "sources": results,
            "reason": (
                "The question requests numerical evidence, but the "
                "top passage contains no explicit numeric value."
            )
        }

    if score > 0 and score >= threshold:
        return {
            "decision": "answer",
            "evidence_score": score,
            "sources": results,
            "reason": "The top passage meets the lexical evidence threshold."
        }

    return {
        "decision": "abstain",
        "evidence_score": score,
        "sources": results,
        "reason": "The top passage did not meet the lexical evidence threshold."
    }
