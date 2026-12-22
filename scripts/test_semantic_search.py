
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore


# Database location
VECTOR_DIRECTORY = (
    PROJECT_ROOT / "data" / "index" / "chroma"
)


def main():

    print("\n========== ASK AWS SEMANTIC SEARCH ==========\n")

    # 1. Load embedding model
    embedding_model = EmbeddingModel()

    # 2. Connect to existing ChromaDB
    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    print(
        "\nTotal documents in database:",
        vector_store.get_collection_count()
    )

    # 3. Ask a question
    query = input("\nEnter your AWS question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 4. Generate query embedding
    query_embedding = (
        embedding_model.generate_query_embedding(query)
    )

    # 5. Retrieve relevant chunks
    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=5
    )

    # 6. Display results
    print("\n========== SEARCH RESULTS ==========\n")

    if not results:
        print("No relevant documents found.")
        return

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("-" * 50)

        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Chunk ID:", result["chunk_id"])
        print("Cosine distance:", round(result["distance"], 4))

        print("\nRetrieved text:")
        print(result["text"][:700])

    print("\n========== SEARCH COMPLETED ==========")


if __name__ == "__main__":
    main()
