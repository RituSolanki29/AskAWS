
from sentence_transformers import CrossEncoder
from typing import List, Dict


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:

    def __init__(self):

        print("Loading cross-encoder model...")

        self.model = CrossEncoder(MODEL_NAME)

        print("Cross-encoder loaded successfully!")

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ):

        if not documents:
            return []

        # Pair the query with each retrieved document
        pairs = [
            (query, document["text"])
            for document in documents
        ]

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        # Attach scores to documents
        reranked_results = []

        for document, score in zip(documents, scores):

            result = document.copy()

            result["reranker_score"] = float(score)

            reranked_results.append(result)

        # Sort by cross-encoder relevance
        reranked_results.sort(
            key=lambda x: x["reranker_score"],
            reverse=True
        )

        return reranked_results[:top_k]
