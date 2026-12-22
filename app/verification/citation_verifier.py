
import re
import unicodedata
from typing import List, Dict


class CitationVerifier:

    # Normalize Unicode dash characters to ordinary ASCII hyphens.
    # This handles filenames copied or generated with non-standard hyphens.
    DASH_TRANSLATION = str.maketrans({
        "\u2010": "-",  # Hyphen
        "\u2011": "-",  # Non-breaking hyphen
        "\u2012": "-",  # Figure dash
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2212": "-",  # Minus sign
    })

    def __init__(self):

        self.citation_pattern = re.compile(
            r"(?:\[|【|\*{1,2})\s*"
            r"(?:Source:\s*)?"
            r"([a-zA-Z0-9_.-]+\.pdf)"
            r"\s*,\s*Page:\s*(\d+)"
            r"\s*(?:\]|】|\*{1,2})",
            re.IGNORECASE
        )

        print("Citation verifier initialized successfully!")

    @classmethod
    def normalize_text(cls, text: str) -> str:

        text = unicodedata.normalize("NFKC", text)

        return text.translate(cls.DASH_TRANSLATION)

    @classmethod
    def normalize_source(cls, source: str) -> str:

        source = cls.normalize_text(source)

        return source.strip().lower()

    def verify(
        self,
        answer: str,
        retrieved_chunks: List[Dict]
    ) -> Dict:

        if not answer:
            return {
                "valid": False,
                "total_citations": 0,
                "valid_citations": [],
                "invalid_citations": [],
                "missing_citations": True,
                "message": "Answer is empty."
            }

        # Collect source-page combinations available in retrieved evidence.
        available_evidence = set()

        for chunk in retrieved_chunks:

            source = self.normalize_source(
                str(chunk.get("source", ""))
            )

            page = str(chunk.get("page", "")).strip()

            if source and page:
                available_evidence.add((source, page))

        # Normalize the answer before extracting citations.
        normalized_answer = self.normalize_text(answer)

        matches = self.citation_pattern.findall(
            normalized_answer
        )

        valid_citations = []
        invalid_citations = []

        for source, page in matches:

            normalized_source = self.normalize_source(source)
            page = page.strip()

            citation = {
                "source": normalized_source,
                "page": int(page)
            }

            citation_key = (normalized_source, page)

            if citation_key in available_evidence:

                valid_citations.append(citation)

            else:

                invalid_citations.append(citation)

        missing_citations = len(matches) == 0

        all_valid = (
            not missing_citations
            and len(invalid_citations) == 0
        )

        return {
            "valid": all_valid,
            "total_citations": len(matches),
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "missing_citations": missing_citations,
            "message": (
                "All citation references match retrieved evidence."
                if all_valid
                else "Citation verification failed. Review the results."
            )
        }

    def print_report(self, result: Dict):

        print("\n========== CITATION VERIFICATION ==========")

        print("Total citations:", result["total_citations"])

        print(
            "Valid citations:",
            len(result["valid_citations"])
        )

        print(
            "Invalid citations:",
            len(result["invalid_citations"])
        )

        print(
            "Missing citations:",
            result["missing_citations"]
        )

        print("Overall status:", result["valid"])
        print("Message:", result["message"])

        if result["valid_citations"]:

            print("\nValid citations:")

            for citation in result["valid_citations"]:

                print(
                    f"Source: {citation['source']} | "
                    f"Page: {citation['page']}"
                )

        if result["invalid_citations"]:

            print("\nInvalid citations:")

            for citation in result["invalid_citations"]:

                print(
                    f"Source: {citation['source']} | "
                    f"Page: {citation['page']}"
                )

        print("===========================================")
