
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
from app.retrieval.reranker import Reranker


PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"

VECTOR_DIRECTORY = (
    PROJECT_ROOT / "data" / "index" / "chroma"
)


def main():

    print("\n========== ASK AWS RERANKER TEST ==========\n")

    # 1. Load documents
    documents = load_all_pdfs(str(PDF_DIRECTORY))

    # 2. Create chunks
    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print("Total chunks:", len(chunks))

    # 3. Initialize retrieval models
    embedding_model = EmbeddingModel()

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    bm25_search = BM25Search(chunks)

    # 4. Get question
    query = input("\nEnter your AWS question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 5. Semantic search
    query_embedding = (
        embedding_model.generate_query_embedding(query)
    )

    semantic_results = vector_store.search(
        query_embedding=query_embedding,
        top_k=20
    )

    # 6. BM25 search
    bm25_results = bm25_search.search(
        query=query,
        top_k=20
    )

    # 7. Hybrid retrieval
    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        k=60,
        top_k=20
    )

    print("\nHybrid candidates:", len(hybrid_results))

    # 8. Cross-encoder reranking
    reranker = Reranker()

    reranked_results = reranker.rerank(
        query=query,
        documents=hybrid_results,
        top_k=5
    )

    # 9. Display final results
    print("\n========== RERANKED RESULTS ==========\n")

    for index, result in enumerate(reranked_results, start=1):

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
            "Reranker Score:",
            round(result["reranker_score"], 4)
        )

        print("\nRetrieved text:")
        print(result["text"][:700])

    print("\n========== RERANKING COMPLETED ==========")


if __name__ == "__main__":
    main()
