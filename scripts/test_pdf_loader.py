
import sys
from pathlib import Path

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_all_pdfs

PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"

print("Starting PDF ingestion...\n")

documents = load_all_pdfs(str(PDF_DIRECTORY))

print("\n========== PDF LOADER RESULTS ==========")

print("Total extracted pages:", len(documents))

if documents:
    print("\nFirst extracted page:")
    print("Source:", documents[0]["source"])
    print("Page:", documents[0]["page"])
    print("Text preview:")
    print(documents[0]["text"][:500])
else:
    print("No extractable text found.")
