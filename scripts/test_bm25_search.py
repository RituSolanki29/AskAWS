
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks
from app.retrieval.bm25_search import BM25Search


PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def main():

    print("\n========== ASK AWS BM25 SEARCH ==========\n")

    # 1. Load AWS PDFs
    print("Loading PDF documents...")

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

    # 3. Build BM25 index
    bm25_search = BM25Search(chunks)

    # 4. Accept user question
    query = input("\nEnter your AWS question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 5. Retrieve results
    results = bm25_search.search(
        query=query,
        top_k=5
    )

    # 6. Display results
    print("\n========== BM25 SEARCH RESULTS ==========\n")

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("-" * 50)

        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Chunk ID:", result["chunk_id"])
        print("BM25 Score:", round(result["bm25_score"], 4))

        print("\nRetrieved text:")
        print(result["text"][:700])

    print("\n========== BM25 SEARCH COMPLETED ==========")


if __name__ == "__main__":
    main()
