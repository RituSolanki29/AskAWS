
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.claim_verifier import ClaimVerifier


def main():

    verifier = ClaimVerifier()
    model = verifier.model

    print("\n========== NLI MODEL DIAGNOSTICS ==========\n")

    print("Model:", model.model.config._name_or_path)
    print("ID to label:", model.model.config.id2label)
    print("Label to ID:", model.model.config.label2id)

    tests = [
        {
            "name": "EC2 Instance Connect - exact meaning",
            "evidence": (
                "This enables you to benefit from the EC2 Instance "
                "Connect capability to push a public key to the instance."
            ),
            "claim": (
                "EC2 Instance Connect can push a public key to the instance."
            )
        },
        {
            "name": "EC2 Instance Connect - generated claim",
            "evidence": (
                "This enables you to benefit from the EC2 Instance "
                "Connect capability to push a public key to the instance."
            ),
            "claim": (
                "This pushes a temporary public key to the instance "
                "and opens an SSH session."
            )
        },
        {
            "name": "Session Manager",
            "evidence": (
                "As an alternative to key pairs, you can use AWS Systems "
                "Manager Session Manager to connect to your instance "
                "with an interactive browser-based shell or the AWS CLI."
            ),
            "claim": (
                "Session Manager provides a browser-based shell "
                "without needing SSH keys."
            )
        },
        {
            "name": "Direct factual support",
            "evidence": (
                "Amazon EC2 doesn't keep a copy of your private key."
            ),
            "claim": (
                "Amazon EC2 does not keep a copy of your private key."
            )
        }
    ]

    for test in tests:

        premise = test["evidence"]
        hypothesis = test["claim"]

        print("\nTest:", test["name"])
        print("Premise:", premise)
        print("Hypothesis:", hypothesis)

        # Correct NLI order: premise first, hypothesis second.
        forward_logits = model.predict(
            [(premise, hypothesis)],
            apply_softmax=False
        )

        forward_probs = torch.softmax(
            torch.as_tensor(forward_logits),
            dim=1
        )[0]

        print("\nCorrect order (evidence, claim):")

        for index, probability in enumerate(forward_probs):
            label = model.model.config.id2label[index]
            print(f"  {label}: {probability.item():.6f}")

        # Diagnostic only: reverse the pair to compare model behavior.
        reverse_logits = model.predict(
            [(hypothesis, premise)],
            apply_softmax=False
        )

        reverse_probs = torch.softmax(
            torch.as_tensor(reverse_logits),
            dim=1
        )[0]

        print("\nReversed order (claim, evidence):")

        for index, probability in enumerate(reverse_probs):
            label = model.model.config.id2label[index]
            print(f"  {label}: {probability.item():.6f}")

        print("-" * 65)


if __name__ == "__main__":
    main()
