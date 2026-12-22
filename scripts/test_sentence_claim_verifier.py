
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.claim_verifier import ClaimVerifier


def main():

    verifier = ClaimVerifier()

    tests = [
        {
            "name": "AWS CLI version requirement",
            "claim": "The EC2 Instance Connect SSH command requires AWS CLI version 2.",
            "evidence": (
                "If you get an error when using these commands, "
                "make sure that you're using AWS CLI version 2, "
                "because the ssh command is only available in this major version."
            ),
            "expected": "SUPPORTED"
        },
        {
            "name": "Imperative security group instruction",
            "claim": (
                "The security group does not allow inbound SSH traffic."
            ),
            "evidence": (
                "Ensure that the security group associated with your "
                "instance allows incoming SSH traffic from your IP address."
            ),
            "expected": "INSUFFICIENT_EVIDENCE"
        },
        {
            "name": "Direct factual support",
            "claim": (
                "Amazon EC2 does not keep a copy of your private key."
            ),
            "evidence": (
                "Amazon EC2 doesn't keep a copy of your private key."
            ),
            "expected": "SUPPORTED"
        },
        {
            "name": "Hedged evidence",
            "claim": (
                "Every local computer has an SSH client installed."
            ),
            "evidence": (
                "Your local computer might have an SSH client installed by default."
            ),
            "expected": "INSUFFICIENT_EVIDENCE"
        }
    ]

    print("\n========== CLAIM VERIFIER TESTS ==========\n")

    for test in tests:

        result = verifier.verify_claim(
            claim=test["claim"],
            evidence=test["evidence"]
        )

        print("Test:", test["name"])
        print("Expected:", test["expected"])
        print("Actual:", result["status"])
        print("Confidence:", result["confidence"])

        if result["status"] == test["expected"]:
            print("Result: PASS")
        else:
            print("Result: REVIEW")

        if result.get("message"):
            print("Message:", result["message"])

        print("-" * 50)


if __name__ == "__main__":
    main()
