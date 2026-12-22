
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.claim_verifier import ClaimVerifier


def main():

    print("\n========== ASK AWS CLAIM VERIFICATION TEST ==========\n")

    verifier = ClaimVerifier()

    # Evidence retrieved from AWS documentation
    evidence = """
    The security group attached to an EC2 instance must allow
    inbound SSH traffic on TCP port 22 from the client's IP address.
    The instance must also be reachable through an appropriate
    network configuration.
    """

    # Three test cases
    test_cases = [

        {
            "name": "Supported claim",
            "claim": (
                "The EC2 security group must allow inbound "
                "SSH traffic on TCP port 22."
            ),
            "expected": "SUPPORTED"
        },

        {
            "name": "Contradicted claim",
            "claim": (
                "The EC2 security group must allow inbound "
                "SSH traffic on TCP port 443."
            ),
            "expected": "CONTRADICTED"
        },

        {
            "name": "Insufficient evidence",
            "claim": (
                "Every EC2 instance must have an Elastic IP "
                "address to use SSH."
            ),
            "expected": "INSUFFICIENT_EVIDENCE"
        }
    ]

    results = []

    for test in test_cases:

        print(f"\nTesting: {test['name']}")

        result = verifier.verify_claim(
            claim=test["claim"],
            evidence=evidence
        )

        result["expected"] = test["expected"]
        result["test_name"] = test["name"]

        results.append(result)

    # Print detailed verification report
    verifier.print_report(results)

    # Compare predicted and expected results
    print("\n========== TEST SUMMARY ==========\n")

    passed = 0

    for result in results:

        actual = result["status"]
        expected = result["expected"]

        status = "PASS" if actual == expected else "FAIL"

        if status == "PASS":
            passed += 1

        print(f"{result['test_name']}: {status}")
        print(f"Expected: {expected}")
        print(f"Actual:   {actual}")
        print("-" * 40)

    print(f"\nTests passed: {passed}/{len(test_cases)}")

    print("\n========== TEST COMPLETE ==========")


if __name__ == "__main__":
    main()
