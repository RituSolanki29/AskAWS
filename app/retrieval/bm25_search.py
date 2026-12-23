
import re
import pickle
from pathlib import Path
from typing import List, Dict

from rank_bm25 import BM25Okapi


class BM25Search:

    def __init__(self, chunks: List[Dict]):

        if not chunks:
            raise ValueError("No chunks provided for BM25 indexing.")

        self.chunks = chunks

        self.tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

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

    def save(self, file_path: str):

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

        print("BM25 index saved:", path)

    @staticmethod
    def load(file_path: str):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"BM25 index not found: {path}"
            )

        with open(path, "rb") as file:
            instance = pickle.load(file)

        print("BM25 index loaded successfully!")
        print("Total indexed chunks:", len(instance.chunks))

        return instance
