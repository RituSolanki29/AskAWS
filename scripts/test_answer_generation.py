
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

from app.generation.answer_generator import AnswerGenerator
from app.verification.answer_verifier import AnswerVerifier


PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"


def main():

    print("\n========== ASK AWS FULL PIPELINE TEST ==========\n")

    question = "Why can't I connect to my EC2 instance using SSH?"

    # ------------------------------------------------
    # STEP 1: LOAD AWS DOCUMENTS
    # ------------------------------------------------

    print("\nStep 1: Loading AWS documents...\n")

    documents = load_all_pdfs(str(PDF_DIRECTORY))

    print("Total pages loaded:", len(documents))

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print("Total chunks created:", len(chunks))

    # ------------------------------------------------
    # STEP 2: INITIALIZE EMBEDDING MODEL
    # ------------------------------------------------

    print("\nStep 2: Loading embedding model...\n")

    embedding_model = EmbeddingModel()

    # ------------------------------------------------
    # STEP 3: SEMANTIC RETRIEVAL
    # ------------------------------------------------

    print("\nStep 3: Initializing ChromaDB...\n")

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    print(
        "Records available in ChromaDB:",
        vector_store.get_collection_count()
    )

    print("\nPerforming semantic search...\n")

    query_embedding = embedding_model.generate_query_embedding(
        question
    )

    semantic_results = vector_store.search(
        query_embedding,
        top_k=20
    )

    print("Semantic results:", len(semantic_results))

    # ------------------------------------------------
    # STEP 4: BM25 KEYWORD RETRIEVAL
    # ------------------------------------------------

    print("\nStep 4: Building BM25 index...\n")

    bm25_search = BM25Search(chunks)

    bm25_results = bm25_search.search(
        question,
        top_k=20
    )

    print("BM25 results:", len(bm25_results))

    # ------------------------------------------------
    # STEP 5: HYBRID RETRIEVAL USING RRF
    # ------------------------------------------------

    print("\nStep 5: Combining retrieval results...\n")

    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        k=60,
        top_k=20
    )

    print("Hybrid results:", len(hybrid_results))

    # ------------------------------------------------
    # STEP 6: CROSS-ENCODER RERANKING
    # ------------------------------------------------

    print("\nStep 6: Reranking retrieved evidence...\n")

    reranker = Reranker()

    retrieved_docs = reranker.rerank(
        question,
        hybrid_results,
        top_k=5
    )

    print("\nFinal retrieved evidence:")

    for index, doc in enumerate(retrieved_docs, start=1):

        print(f"\nResult {index}")
        print("Source:", doc["source"])
        print("Page:", doc["page"])
        print("Chunk:", doc["chunk_id"])
        print(
            "Reranker score:",
            round(doc["reranker_score"], 4)
        )
        print("Text:", doc["text"][:300])

    # ------------------------------------------------
    # STEP 7: GENERATE ANSWER USING GROQ
    # ------------------------------------------------

    print("\nStep 7: Generating AWS troubleshooting answer...\n")

    generator = AnswerGenerator()

    answer = generator.generate_answer(
        question=question,
        retrieved_chunks=retrieved_docs
    )

    print("\nQUESTION:")
    print(question)

    print("\nASKAWS ANSWER:")
    print(answer)

    # ------------------------------------------------
    # STEP 8: VERIFY ANSWER
    # ------------------------------------------------

    print("\nStep 8: Running combined verification...\n")

    verifier = AnswerVerifier()

    verification_result = verifier.verify(
        answer=answer,
        retrieved_chunks=retrieved_docs
    )

    verifier.print_report(verification_result)

    # ------------------------------------------------
    # STEP 9: FINAL RESULT
    # ------------------------------------------------

    print("\n========== FINAL RESULT ==========")

    if verification_result["valid"]:

        print("Answer verification: PASSED")

    else:

        print("Answer verification: FAILED")

        print(
            "Review unsupported claims, "
            "contradictions, and invalid citations."
        )

    print("\n========== FULL PIPELINE TEST COMPLETE ==========")


if __name__ == "__main__":
    main()
