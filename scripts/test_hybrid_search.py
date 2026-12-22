
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks
from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_search import BM25Search
from app.retrieval.hybrid_search import reciprocal_rank_fusion


PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"


def main():

    print("\n========== ASK AWS HYBRID SEARCH ==========\n")

    # 1. Load documents
    print("Loading AWS documents...")

    documents = load_all_pdfs(str(PDF_DIRECTORY))

    print("Total pages:", len(documents))

    # 2. Create chunks
    print("\nCreating chunks...")

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print("Total chunks:", len(chunks))

    # 3. Initialize semantic search
    print("\nInitializing semantic search...")

    embedding_model = EmbeddingModel()

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    # 4. Initialize BM25 search
    print("\nInitializing BM25 search...")

    bm25_search = BM25Search(chunks)

    # 5. Get user query
    query = input("\nEnter your AWS question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 6. Semantic retrieval
    print("\nRunning semantic search...")

    query_embedding = (
        embedding_model.generate_query_embedding(query)
    )

    semantic_results = vector_store.search(
        query_embedding=query_embedding,
        top_k=10
    )

    # 7. BM25 retrieval
    print("\nRunning BM25 search...")

    bm25_results = bm25_search.search(
        query=query,
        top_k=10
    )

    # 8. Combine both rankings using RRF
    print("\nCombining results using RRF...")

    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        k=60,
        top_k=5
    )

    # 9. Display results
    print("\n========== HYBRID SEARCH RESULTS ==========\n")

    for index, result in enumerate(hybrid_results, start=1):

        print(f"\nResult {index}")
        print("-" * 50)

        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Chunk ID:", result["chunk_id"])

        print(
            "RRF Score:",
            round(result["rrf_score"], 6)
        )

        print(
            "Ranks in retrieval systems:",
            result["retrieval_ranks"]
        )

        print("\nRetrieved text:")
        print(result["text"][:700])

    print("\n========== HYBRID SEARCH COMPLETED ==========")


if __name__ == "__main__":
    main()

