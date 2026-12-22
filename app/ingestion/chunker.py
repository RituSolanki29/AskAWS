
from typing import List, Dict


def create_chunks(
    documents: List[Dict],
    chunk_size: int = 300,
    overlap: int = 60
) -> List[Dict]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    all_chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0
        chunk_number = 1

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                all_chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"],
                    "chunk_id": chunk_number
                })

            chunk_number += 1
            start += chunk_size - overlap

    return all_chunks
