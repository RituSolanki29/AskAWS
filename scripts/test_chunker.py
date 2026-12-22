
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks

# Extract PDF pages
documents = load_all_pdfs(
    str(PROJECT_ROOT / "data" / "raw")
)

# Create chunks
chunks = create_chunks(
    documents,
    chunk_size=300,
    overlap=60
)

print("\n========== CHUNKING RESULTS ==========")

print("Total PDF pages:", len(documents))
print("Total chunks created:", len(chunks))

if chunks:
    print("\nFirst chunk:")
    print("Source:", chunks[0]["source"])
    print("Page:", chunks[0]["page"])
    print("Chunk ID:", chunks[0]["chunk_id"])
    print("Word count:", len(chunks[0]["text"].split()))

    print("\nText preview:")
    print(chunks[0]["text"][:500])
