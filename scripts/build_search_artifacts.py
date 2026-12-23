
import sys
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks
from app.retrieval.bm25_search import BM25Search


PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed"

CHUNKS_PATH = OUTPUT_DIRECTORY / "chunks.pkl"
BM25_PATH = OUTPUT_DIRECTORY / "bm25_index.pkl"


def main():

    print("\n========== ASKAWS SEARCH ARTIFACT BUILDER ==========\n")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 1: Load PDFs

    print("Step 1: Loading AWS documents...")

    documents = load_all_pdfs(str(PDF_DIRECTORY))

    print("Pages loaded:", len(documents))

    # Step 2: Create chunks

    print("\nStep 2: Creating chunks...")

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print("Total chunks:", len(chunks))

    # Step 3: Save chunks

    print("\nStep 3: Saving chunks...")

    with open(CHUNKS_PATH, "wb") as file:

        pickle.dump(
            chunks,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print("Chunks saved:", CHUNKS_PATH)

    # Step 4: Build BM25

    print("\nStep 4: Building BM25 index...")

    bm25_search = BM25Search(chunks)

    # Step 5: Save BM25

    print("\nStep 5: Saving BM25 index...")

    bm25_search.save(str(BM25_PATH))

    print("\n========== BUILD COMPLETE ==========")

    print("Documents/pages:", len(documents))
    print("Chunks:", len(chunks))
    print("Chunks file:", CHUNKS_PATH)
    print("BM25 file:", BM25_PATH)


if __name__ == "__main__":
    main()
