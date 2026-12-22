
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np


MODEL_NAME = "BAAI/bge-small-en-v1.5"


class EmbeddingModel:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        print("Embedding model loaded successfully!")

    def generate_embeddings(
        self,
        texts: List[str]
    ) -> np.ndarray:

        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embeddings

    def generate_query_embedding(self, query: str) -> np.ndarray:

        return self.generate_embeddings([query])[0]
