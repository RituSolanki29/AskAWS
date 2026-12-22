
import re
from typing import List, Dict

from rank_bm25 import BM25Okapi


class BM25Search:

    def __init__(self, chunks: List[Dict]):

        if not chunks:
            raise ValueError("No chunks provided for BM25 indexing.")

        self.chunks = chunks

        # Tokenize every document
        self.tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print("BM25 index created successfully!")
        print("Total indexed chunks:", len(chunks))

    @staticmethod
    def tokenize(text: str) -> List[str]:

        return re.findall(
            r"[a-zA-Z0-9]+",
            text.lower()
        )

    def search(self, query: str, top_k: int = 5):

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Sort documents by BM25 score
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index]

            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"],
                "bm25_score": float(scores[index])
            })

        return results
