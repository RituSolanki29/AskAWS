
import sys
import json
import time
from pathlib import Path
from datetime import datetime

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

DATASET_PATH = PROJECT_ROOT / "eval" / "evaluation_dataset.json"
REPORT_PATH = PROJECT_ROOT / "eval" / "answer_generation_report.json"


def make_json_safe(value):
    """Convert nested values into JSON-serializable values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def load_evaluation_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list.")

    return dataset


def main():

    print("\n========== ASKAWS ANSWER GENERATION EVALUATION ==========\n")

    dataset = load_evaluation_dataset()

    print("Evaluation questions:", len(dataset))

    # ------------------------------------------------
    # STEP 1: LOAD DOCUMENTS AND CREATE CHUNKS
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
    # STEP 2: INITIALIZE MODELS AND RETRIEVAL
    # ------------------------------------------------

    print("\nStep 2: Initializing retrieval components...\n")

    embedding_model = EmbeddingModel()

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    print(
        "ChromaDB records:",
        vector_store.get_collection_count()
    )

    bm25_search = BM25Search(chunks)

    reranker = Reranker()

    # ------------------------------------------------
    # STEP 3: INITIALIZE GENERATION AND VERIFICATION
    # ------------------------------------------------

    print("\nStep 3: Initializing answer generation and verification...\n")

    generator = AnswerGenerator()

    verifier = AnswerVerifier()

    # ------------------------------------------------
    # STEP 4: EVALUATE EACH QUESTION
    # ------------------------------------------------

    detailed_results = []

    for index, item in enumerate(dataset, start=1):

        question_id = item["id"]
        question = item["question"]

        print("\n" + "=" * 65)
        print(f"QUESTION {index}/{len(dataset)}")
        print("=" * 65)

        print("ID:", question_id)
        print("Question:", question)

        result = {
            "id": question_id,
            "question": question,
            "expected_topics": item.get("expected_topics", []),
            "expected_source": item.get("source"),
            "status": "FAILED"
        }

        try:

            # ----------------------------------------
            # A. SEMANTIC RETRIEVAL
            # ----------------------------------------

            query_embedding = (
                embedding_model.generate_query_embedding(question)
            )

            semantic_results = vector_store.search(
                query_embedding,
                top_k=20
            )

            # ----------------------------------------
            # B. BM25 RETRIEVAL
            # ----------------------------------------

            bm25_results = bm25_search.search(
                question,
                top_k=20
            )

            # ----------------------------------------
            # C. HYBRID RETRIEVAL
            # ----------------------------------------

            hybrid_results = reciprocal_rank_fusion(
                semantic_results,
                bm25_results,
                k=60,
                top_k=20
            )

            # ----------------------------------------
            # D. RERANKING
            # ----------------------------------------

            retrieved_docs = reranker.rerank(
                question,
                hybrid_results,
                top_k=5
            )

            result["retrieved_evidence"] = [
                {
                    "rank": rank,
                    "source": doc.get("source"),
                    "page": doc.get("page"),
                    "chunk_id": doc.get("chunk_id"),
                    "reranker_score": doc.get("reranker_score"),
                    "text": doc.get("text")
                }
                for rank, doc in enumerate(retrieved_docs, start=1)
            ]

            # ----------------------------------------
            # E. ANSWER GENERATION
            # ----------------------------------------

            print("\nGenerating answer...")

            generation_start = time.perf_counter()

            answer = generator.generate_answer(
                question=question,
                retrieved_chunks=retrieved_docs
            )

            generation_time = (
                time.perf_counter() - generation_start
            )

            result["answer"] = answer
            result["generation_time_seconds"] = round(
                generation_time, 3
            )

            print("\nGenerated answer:\n")
            print(answer)

            # ----------------------------------------
            # F. ANSWER VERIFICATION
            # ----------------------------------------

            print("\nRunning answer verification...")

            verification_start = time.perf_counter()

            verification_result = verifier.verify(
                answer=answer,
                retrieved_chunks=retrieved_docs
            )

            verification_time = (
                time.perf_counter() - verification_start
            )

            result["verification"] = make_json_safe(
                verification_result
            )

            result["verification_time_seconds"] = round(
                verification_time, 3
            )

            result["status"] = "COMPLETED"

            # ----------------------------------------
            # G. PRINT BASIC RESULT
            # ----------------------------------------

            print("\nVerification summary:")

            if isinstance(verification_result, dict):

                print(
                    "Valid:",
                    verification_result.get("valid", "Not available")
                )

                print(
                    "Answer quality:",
                    verification_result.get(
                        "answer_quality", "Not available"
                    )
                )

                print(
                    "Overall status:",
                    verification_result.get(
                        "overall_valid", "Not available"
                    )
                )

            print(
                "\nGeneration time:",
                round(generation_time, 3),
                "seconds"
            )

            print(
                "Verification time:",
                round(verification_time, 3),
                "seconds"
            )

            print("\nQuestion evaluation completed.")

        except Exception as error:

            result["error"] = str(error)

            print("\nERROR while evaluating this question:")
            print(error)

            print("Continuing with the next question...")

        detailed_results.append(
            make_json_safe(result)
        )

        # Save progress after every question.
        report = {
            "project": "AskAWS",
            "evaluation_type": "Answer Generation Evaluation",
            "evaluation_date": datetime.now().isoformat(),
            "total_questions": len(dataset),
            "completed_questions": sum(
                r["status"] == "COMPLETED"
                for r in detailed_results
            ),
            "failed_questions": sum(
                r["status"] == "FAILED"
                for r in detailed_results
            ),
            "results": detailed_results
        }

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(REPORT_PATH, "w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

    # ------------------------------------------------
    # STEP 5: FINAL SUMMARY
    # ------------------------------------------------

    completed = sum(
        item["status"] == "COMPLETED"
        for item in detailed_results
    )

    failed = len(detailed_results) - completed

    print("\n" + "=" * 65)
    print("ANSWER GENERATION EVALUATION SUMMARY")
    print("=" * 65)

    print("Total questions:", len(dataset))
    print("Completed:", completed)
    print("Failed:", failed)

    print("\nReport saved to:")
    print(REPORT_PATH)

    print("\n========== EVALUATION COMPLETED ==========\n")


if __name__ == "__main__":
    main()
