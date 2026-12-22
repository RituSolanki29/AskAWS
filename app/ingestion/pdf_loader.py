
import pymupdf
from pathlib import Path
from typing import List, Dict


def load_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from a PDF page by page.

    Returns a list of dictionaries containing:
    - text
    - source
    - page
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    pdf = pymupdf.open(path)

    try:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            # Skip pages without extractable text
            if not text:
                continue

            documents.append({
                "text": text,
                "source": path.name,
                "page": page_number
            })
    finally:
        pdf.close()

    return documents


def load_all_pdfs(directory: str) -> List[Dict]:
    """
    Load every PDF inside a directory.
    """

    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    all_documents = []

    pdf_files = sorted(directory_path.glob("*.pdf"))

    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")

        documents = load_pdf(str(pdf_file))

        print(f"Extracted {len(documents)} pages")

        all_documents.extend(documents)

    return all_documents
