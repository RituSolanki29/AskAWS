
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import CrossEncoder
import numpy as np

def predict(model, premise, hypothesis):
    logits = np.asarray(
        model.predict(
            [(premise, hypothesis)],
            apply_softmax=False
        )
    ).reshape(-1)

    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()

    labels = model.model.config.id2label
    prediction = labels[int(np.argmax(probabilities))]

    return prediction, probabilities

def main():
    print("\n========== SENTENCE LEVEL NLI TEST ==========\n")

    model = CrossEncoder(
        "cross-encoder/nli-deberta-v3-small",
        device="cpu"
    )

    evidence_sentences = [
        "Amazon EC2 doesn't keep a copy of your private key.",
        "There is no way to recover a private key if you lose it.",
        "However, there can still be a way to connect to instances for which you've lost the private key."
    ]

    full_evidence = " ".join(evidence_sentences)

    test_cases = [
        (
            "Standalone exact statement",
            evidence_sentences[0],
            evidence_sentences[0]
        ),
        (
            "Full paragraph",
            full_evidence,
            evidence_sentences[0]
        ),
        (
            "First sentence only",
            evidence_sentences[0],
            "Amazon EC2 doesn't keep a copy of your private key."
        ),
        (
            "First two sentences",
            " ".join(evidence_sentences[:2]),
            evidence_sentences[0]
        ),
        (
            "Paraphrase with first sentence",
            evidence_sentences[0],
            "EC2 does not store users' private SSH keys."
        ),
        (
            "Paraphrase with full paragraph",
            full_evidence,
            "EC2 does not store users' private SSH keys."
        )
    ]

    for name, premise, hypothesis in test_cases:
        prediction, probabilities = predict(
            model, premise, hypothesis
        )

        print(f"\nTest: {name}")
        print("Premise:", premise)
        print("Hypothesis:", hypothesis)
        print("Prediction:", prediction)
        print("Probabilities:", probabilities)

    print("\n========== TEST COMPLETE ==========")

if __name__ == "__main__":
    main()
