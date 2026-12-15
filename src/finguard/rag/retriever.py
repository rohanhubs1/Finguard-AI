"""Hybrid Retriever combining BM25 lexical search and vector similarity via Reciprocal Rank Fusion."""

import json
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.finguard.config import settings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class HybridPolicyRetriever:
    """Dual-index (BM25 + Dense/TF-IDF Vector) retriever with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, policies_path: Path | None = None) -> None:
        path = policies_path or settings.policies_path
        with path.open("r", encoding="utf-8") as f:
            self.policies: list[dict] = json.load(f)

        self.corpus_texts = [
            f"{p['title']} {p['category']} {p['content']}" for p in self.policies
        ]

        # Sparse BM25 index
        tokenized_corpus = [_tokenize(doc) for doc in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Dense/vector index ('tfidf' zero-download local or 'sentence_transformers')
        self.backend = settings.embedding_backend
        if self.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer

                self.st_model = SentenceTransformer(settings.embedding_model)
                self.doc_embeddings = self.st_model.encode(
                    self.corpus_texts, normalize_embeddings=True
                )
            except ImportError:
                self.backend = "tfidf"

        if self.backend == "tfidf":
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self.doc_vectors = self.vectorizer.fit_transform(self.corpus_texts)

    def _vector_scores(self, query: str) -> np.ndarray:
        if self.backend == "sentence_transformers":
            q_emb = self.st_model.encode([query], normalize_embeddings=True)
            return (q_emb @ self.doc_embeddings.T)[0]
        q_vec = self.vectorizer.transform([query])
        return cosine_similarity(q_vec, self.doc_vectors)[0]

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve top_k policies using Reciprocal Rank Fusion over BM25 and vector ranks."""
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        vec_scores = self._vector_scores(query)

        bm25_ranks = np.argsort(-bm25_scores)
        vec_ranks = np.argsort(-vec_scores)

        rrf_scores = np.zeros(len(self.policies), dtype=float)
        k = settings.rrf_k
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (k + rank + 1)
        for rank, idx in enumerate(vec_ranks):
            rrf_scores[idx] += 1.0 / (k + rank + 1)

        top_indices = np.argsort(-rrf_scores)[:top_k]
        results = []
        for idx in top_indices:
            pol = self.policies[idx]
            results.append(
                {
                    "policy_id": pol["policy_id"],
                    "title": pol["title"],
                    "category": pol["category"],
                    "recommended_action": pol["recommended_action"],
                    "content": pol["content"],
                    "rrf_score": round(float(rrf_scores[idx]), 5),
                }
            )
        return results
