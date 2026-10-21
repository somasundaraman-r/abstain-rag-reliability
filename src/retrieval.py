
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_documents(path=None):
    """Load the document corpus from JSON."""
    file_path = Path(path) if path else PROJECT_ROOT / "data" / "documents.json"

    with file_path.open("r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("The document corpus is empty.")

    required = {"id", "title", "text"}
    for document in documents:
        if not required.issubset(document):
            raise ValueError(f"Document is missing required fields: {document}")

    return documents


def tokenize(text):
    """Simple, deterministic lowercase word tokenizer."""
    return re.findall(r"\b[a-z0-9]+(?:['’-][a-z0-9]+)*\b", text.lower())


class RetrievalEngine:
    """Compare TF-IDF, BM25, and reciprocal-rank-fusion retrieval."""

    def __init__(self, documents=None):
        self.documents = documents if documents is not None else load_documents()

        if not self.documents:
            raise ValueError("At least one document is required.")

        self.texts = [
            f"{doc['title']}. {doc['text']}" for doc in self.documents
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self.document_matrix = self.vectorizer.fit_transform(self.texts)

        self.tokenized_documents = [tokenize(text) for text in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_documents)

    def _format_results(self, indices, scores, method, top_k):
        results = []

        for index in indices[:top_k]:
            document = self.documents[int(index)]
            results.append({
                "doc_id": document["id"],
                "title": document["title"],
                "text": document["text"],
                "score": float(scores[int(index)]),
                "method": method
            })

        return results

    def search(self, query, method="hybrid", top_k=3):
        """Return ranked documents for a non-empty query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        top_k = min(top_k, len(self.documents))
        query_tokens = tokenize(query)

        if not query_tokens:
            raise ValueError("Query must contain at least one searchable token.")

        if method == "tfidf":
            query_vector = self.vectorizer.transform([query])
            scores = cosine_similarity(
                query_vector, self.document_matrix
            ).ravel()
            indices = sorted(
                range(len(scores)),
                key=lambda i: (-scores[i], i)
            )
            return self._format_results(indices, scores, method, top_k)

        if method == "bm25":
            scores = self.bm25.get_scores(query_tokens)
            indices = sorted(
                range(len(scores)),
                key=lambda i: (-scores[i], i)
            )
            return self._format_results(indices, scores, method, top_k)

        if method == "hybrid":
            tfidf_scores = cosine_similarity(
                self.vectorizer.transform([query]),
                self.document_matrix
            ).ravel()
            bm25_scores = self.bm25.get_scores(query_tokens)

            tfidf_rank = sorted(
                range(len(tfidf_scores)),
                key=lambda i: (-tfidf_scores[i], i)
            )
            bm25_rank = sorted(
                range(len(bm25_scores)),
                key=lambda i: (-bm25_scores[i], i)
            )

            # Reciprocal Rank Fusion: combine ranks, not incompatible raw scores.
            rrf_scores = [0.0] * len(self.documents)
            rank_constant = 60

            for ranking in (tfidf_rank, bm25_rank):
                for rank, index in enumerate(ranking, start=1):
                    rrf_scores[index] += 1.0 / (rank_constant + rank)

            indices = sorted(
                range(len(rrf_scores)),
                key=lambda i: (-rrf_scores[i], i)
            )
            return self._format_results(indices, rrf_scores, method, top_k)

        raise ValueError(
            "Unknown method. Choose 'tfidf', 'bm25', or 'hybrid'."
        )
