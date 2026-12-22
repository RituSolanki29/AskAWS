
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_search import BM25Search
from app.retrieval.hybrid_search import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker


DATASET_PATH = PROJECT_ROOT / "eval" / "evaluation_dataset.json"
PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"

TOP_K_RETRIEVAL = 20
TOP_K_FINAL = 5


def normalize_source(source):
    return Path(str(source)).name.lower().strip()


def is_relevant(result, expected_source):
    return (
        normalize_source(result.get("source", ""))
        == normalize_source(expected_source)
    )


def calculate_hit_at_k(results, expected_source, k):
    return int(any(
        is_relevant(result, expected_source)
        for result in results[:k]
    ))


def calculate_reciprocal_rank(results, expected_source):
    for rank, result in enumerate(results, start=1):
        if is_relevant(result, expected_source):
            return 1 / rank

    return 0.0


def evaluate_method(results, expected_source):
    return {
        "hit_at_1": calculate_hit_at_k(results, expected_source, 1),
        "hit_at_5": calculate_hit_at_k(results, expected_source, 5),
        "hit_at_10": calculate_hit_at_k(results, expected_source, 10),
        "mrr": calculate_reciprocal_rank(results, expected_source)
    }


def print_metrics(name, metrics, total):
    hit1 = sum(m["hit_at_1"] for m in metrics) / total
    hit5 = sum(m["hit_at_5"] for m in metrics) / total
    hit10 = sum(m["hit_at_10"] for m in metrics) / total
    mrr = sum(m["mrr"] for m in metrics) / total

    print(f"\n{name}")
    print("-" * 45)
    print(f"Hit@1  : {hit1:.2%}")
    print(f"Hit@5  : {hit5:.2%}")
    print(f"Hit@10 : {hit10:.2%}")
    print(f"MRR    : {mrr:.4f}")

    return {
        "hit_at_1": round(hit1, 4),
        "hit_at_5": round(hit5, 4),
        "hit_at_10": round(hit10, 4),
        "mrr": round(mrr, 4)
    }


def main():

    print("\n========== ASKAWS RETRIEVAL EVALUATION ==========\n")

    # --------------------------------------------------
    # Step 1: Load evaluation dataset
    # --------------------------------------------------

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    total_questions = len(dataset)

    print(f"Evaluation questions: {total_questions}")

    # --------------------------------------------------
    # Step 2: Load documents and create BM25 index
    # --------------------------------------------------

    print("\nLoading AWS documents...")

    documents = load_all_pdfs(str(PDF_DIRECTORY))

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print(f"Total chunks loaded: {len(chunks)}")

    bm25 = BM25Search(chunks)

    # --------------------------------------------------
    # Step 3: Initialize semantic retrieval
    # --------------------------------------------------

    print("\nInitializing embedding model...")

    embedding_model = EmbeddingModel()

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    print(
        f"Vector database records: "
        f"{vector_store.get_collection_count()}"
    )

    # --------------------------------------------------
    # Step 4: Initialize reranker
    # --------------------------------------------------

    print("\nInitializing cross-encoder reranker...")

    reranker = Reranker()

    # --------------------------------------------------
    # Step 5: Evaluate each question
    # --------------------------------------------------

    semantic_metrics = []
    bm25_metrics = []
    hybrid_metrics = []
    reranker_metrics = []

    detailed_results = []

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_source = item["source"]

        print("\n" + "=" * 65)
        print(f"Question {index}/{total_questions}")
        print(f"QUESTION: {question}")
        print(f"EXPECTED SOURCE: {expected_source}")

        # Semantic retrieval
        start = time.perf_counter()

        query_embedding = (
            embedding_model.generate_query_embedding(question)
        )

        semantic_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=TOP_K_RETRIEVAL
        )

        semantic_time = time.perf_counter() - start

        # BM25 retrieval
        start = time.perf_counter()

        bm25_results = bm25.search(
            query=question,
            top_k=TOP_K_RETRIEVAL
        )

        bm25_time = time.perf_counter() - start

        # Hybrid retrieval using RRF
        start = time.perf_counter()

        hybrid_results = reciprocal_rank_fusion(
            semantic_results,
            bm25_results,
            k=60,
            top_k=TOP_K_RETRIEVAL
        )

        hybrid_time = time.perf_counter() - start

        # Cross-encoder reranking
        start = time.perf_counter()

        reranked_results = reranker.rerank(
            query=question,
            documents=hybrid_results,
            top_k=TOP_K_FINAL
        )

        reranker_time = time.perf_counter() - start

        # Calculate metrics
        semantic_score = evaluate_method(
            semantic_results, expected_source
        )

        bm25_score = evaluate_method(
            bm25_results, expected_source
        )

        hybrid_score = evaluate_method(
            hybrid_results, expected_source
        )

        reranker_score = evaluate_method(
            reranked_results, expected_source
        )

        semantic_metrics.append(semantic_score)
        bm25_metrics.append(bm25_score)
        hybrid_metrics.append(hybrid_score)
        reranker_metrics.append(reranker_score)

        print("\nRetrieval results:")

        print(
            "Semantic:",
            "FOUND" if semantic_score["hit_at_5"] else "NOT FOUND"
        )

        print(
            "BM25:",
            "FOUND" if bm25_score["hit_at_5"] else "NOT FOUND"
        )

        print(
            "Hybrid:",
            "FOUND" if hybrid_score["hit_at_5"] else "NOT FOUND"
        )

        print(
            "Reranker:",
            "FOUND" if reranker_score["hit_at_5"] else "NOT FOUND"
        )

        print("\nTop reranked documents:")

        for rank, result in enumerate(reranked_results, start=1):

            print(
                f"{rank}. "
                f"Source: {result.get('source')} | "
                f"Page: {result.get('page')} | "
                f"Score: {result.get('reranker_score', 0):.4f}"
            )

       
        detailed_results.append({
            "id": item["id"],
            "question": question,
            "expected_source": expected_source,

            "semantic": semantic_score,
            "bm25": bm25_score,
            "hybrid": hybrid_score,
            "reranker": reranker_score,

            "retrieved_passages": {
                "semantic": [
                    {
                        "source": r.get("source"),
                        "page": r.get("page"),
                        "text": r.get("text", "")
                    }
                    for r in semantic_results[:5]
                ],

                "bm25": [
                    {
                        "source": r.get("source"),
                        "page": r.get("page"),
                        "text": r.get("text", "")
                    }
                    for r in bm25_results[:5]
                ],

                "hybrid": [
                    {
                        "source": r.get("source"),
                        "page": r.get("page"),
                        "text": r.get("text", "")
                    }
                    for r in hybrid_results[:5]
                ],

                "reranker": [
                    {
                        "source": r.get("source"),
                        "page": r.get("page"),
                        "text": r.get("text", ""),
                        "score": r.get("reranker_score")
                    }
                    for r in reranked_results[:5]
                ]
            },

            "timings_seconds": {
                "semantic": round(semantic_time, 4),
                "bm25": round(bm25_time, 4),
                "hybrid": round(hybrid_time, 4),
                "reranker": round(reranker_time, 4)
            }
        })

    # --------------------------------------------------
    # Step 6: Overall evaluation
    # --------------------------------------------------

    print("\n\n========== OVERALL EVALUATION ==========")

    overall = {}

    overall["semantic"] = print_metrics(
        "SEMANTIC RETRIEVAL",
        semantic_metrics,
        total_questions
    )

    overall["bm25"] = print_metrics(
        "BM25 RETRIEVAL",
        bm25_metrics,
        total_questions
    )

    overall["hybrid"] = print_metrics(
        "HYBRID RETRIEVAL",
        hybrid_metrics,
        total_questions
    )

    overall["reranker"] = print_metrics(
        "CROSS-ENCODER RERANKING",
        reranker_metrics,
        total_questions
    )

    # --------------------------------------------------
    # Step 7: Save evaluation report
    # --------------------------------------------------

    report = {
        "total_questions": total_questions,
        "top_k_retrieval": TOP_K_RETRIEVAL,
        "top_k_final": TOP_K_FINAL,
        "evaluation_type": "expected_source_matching",
        "overall_metrics": overall,
        "detailed_results": detailed_results
    }

    output_path = PROJECT_ROOT / "eval" / "retrieval_evaluation_report.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nEvaluation report saved to:")
    print(output_path)

    print("\n========== EVALUATION COMPLETED ==========\n")


if __name__ == "__main__":
    main()
