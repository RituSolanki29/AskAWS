
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import CrossEncoder
import numpy as np


def main():

    print("\n========== NLI RAW OUTPUT TEST ==========\n")

    model = CrossEncoder(
        "cross-encoder/nli-deberta-v3-small",
        device="cpu"
    )

    print("Label mapping:", model.model.config.id2label)

    test_cases = [

        (
            "Exact match",
            "Amazon EC2 doesn't keep a copy of your private key.",
            "Amazon EC2 doesn't keep a copy of your private key."
        ),

        (
            "Known entailment example",
            "A man is eating pizza.",
            "A man eats something."
        ),

        (
            "Known neutral example",
            "A black race car starts up in front of a crowd of people.",
            "A man is driving down a lonely road."
        ),

        (
            "Clear contradiction",
            "Amazon EC2 doesn't keep a copy of your private key.",
            "Amazon EC2 stores a copy of every user's private key."
        )

    ]

    labels = model.model.config.id2label

    for name, premise, hypothesis in test_cases:

        print("\nTest:", name)

        print("Premise:", premise)
        print("Hypothesis:", hypothesis)

        raw_scores = model.predict(
            [(premise, hypothesis)],
            apply_softmax=False
        )

        raw_scores = np.asarray(raw_scores).reshape(-1)

        probabilities = np.exp(
            raw_scores - np.max(raw_scores)
        )

        probabilities = probabilities / probabilities.sum()

        predicted_index = int(np.argmax(raw_scores))

        print("Raw logits:", raw_scores)
        print("Probabilities:", probabilities)
        print("Predicted label:", labels[predicted_index])

    print("\n========== TEST COMPLETE ==========")


if __name__ == "__main__":
    main()
