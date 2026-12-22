
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks
from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore


# Project paths
PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"

# Configuration
BATCH_SIZE = 64


def main():

    print("\n========== ASK AWS VECTOR INDEXING ==========\n")

    # 1. Extract PDF documents
    print("Step 1: Loading PDF documents...")

    documents = load_all_pdfs(str(PDF_DIRECTORY))

    print(f"Total pages extracted: {len(documents)}")

    # 2. Create text chunks
    print("\nStep 2: Creating text chunks...")

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    print(f"Total chunks created: {len(chunks)}")

    # 3. Load embedding model
    print("\nStep 3: Loading embedding model...")

    embedding_model = EmbeddingModel()

    # 4. Initialize ChromaDB
    print("\nStep 4: Initializing ChromaDB...")

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    # 5. Generate and store embeddings in batches
    print("\nStep 5: Generating embeddings and storing chunks...")

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["text"] for chunk in batch
        ]

        embeddings = embedding_model.generate_embeddings(texts)

        vector_store.add_chunks(batch, embeddings)

        print(
            f"Progress: {min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    # 6. Verify database
    print("\n========== INDEXING COMPLETE ==========")

    print(
        "Total records in ChromaDB:",
        vector_store.get_collection_count()
    )

    print("Database location:", VECTOR_DIRECTORY)


if __name__ == "__main__":
    main()
