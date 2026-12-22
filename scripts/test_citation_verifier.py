
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.citation_verifier import CitationVerifier


def main():

    print("\n========== ASK AWS CITATION TEST ==========\n")

    # Sample retrieved evidence
    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 1,
            "text": "SSH connection prerequisites..."
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1564,
            "chunk_id": 1,
            "text": "Private key and username information..."
        }
    ]

    # Sample answer containing valid and invalid citations
    answer = """
    Check whether your security group allows inbound SSH traffic.

    [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

    Verify that you are using the correct private key.

    [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564]

    Check your database configuration.

    [Source: unknown-document.pdf, Page: 100]
    """

    verifier = CitationVerifier()

    result = verifier.verify(
        answer,
        retrieved_chunks
    )

    verifier.print_report(result)


if __name__ == "__main__":
    main()
