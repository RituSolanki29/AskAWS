
import json
import math
from pathlib import Path
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "eval" / "passage_relevance_dataset.json"
REPORT_PATH = PROJECT_ROOT / "eval" / "passage_relevance_report.json"


def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Support either a list or a dictionary containing the annotations.
    if isinstance(data, list):
        passages = data
    else:
        passages = data.get("passages", data.get("annotations", []))

    if not passages:
        raise ValueError("No passage annotations found in the dataset.")

    required_fields = ["question_id", "rank", "relevance"]

    for index, passage in enumerate(passages):

        for field in required_fields:
            if field not in passage:
                raise ValueError(
                    f"Missing '{field}' in passage at index {index}."
                )

        if passage["relevance"] not in [0, 1, 2]:
            raise ValueError(
                f"Invalid relevance label at index {index}: "
                f"{passage['relevance']}"
            )

    return passages


def precision_at_k(passages, k):

    top_k = passages[:k]

    if not top_k:
        return 0.0

    relevant = sum(
        1 for p in top_k if p["relevance"] >= 1
    )

    return relevant / k


def direct_precision_at_k(passages, k):

    top_k = passages[:k]

    if not top_k:
        return 0.0

    directly_relevant = sum(
        1 for p in top_k if p["relevance"] == 2
    )

    return directly_relevant / k


def reciprocal_rank(passages):

    for passage in passages:

        if passage["relevance"] >= 1:
            return 1 / passage["rank"]

    return 0.0


def dcg_at_k(passages, k):

    score = 0.0

    for index, passage in enumerate(passages[:k]):

        relevance = passage["relevance"]

        gain = (2 ** relevance) - 1
        discount = math.log2(index + 2)

        score += gain / discount

    return score


def ndcg_at_k(passages, k):

    actual_dcg = dcg_at_k(passages, k)

    ideal_passages = sorted(
        passages,
        key=lambda p: p["relevance"],
        reverse=True
    )

    ideal_dcg = dcg_at_k(ideal_passages, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate():

    print("\n========== PASSAGE RELEVANCE EVALUATION ==========\n")

    passages = load_dataset()

    grouped = defaultdict(list)

    for passage in passages:
        grouped[passage["question_id"]].append(passage)

    question_results = []

    for question_id, question_passages in sorted(grouped.items()):

        question_passages.sort(key=lambda p: p["rank"])

        p1 = precision_at_k(question_passages, 1)
        p3 = precision_at_k(question_passages, 3)
        p5 = precision_at_k(question_passages, 5)

        dp5 = direct_precision_at_k(question_passages, 5)

        mrr = reciprocal_rank(question_passages)
        ndcg = ndcg_at_k(question_passages, 5)

        result = {
            "question_id": question_id,
            "precision_at_1": round(p1, 4),
            "precision_at_3": round(p3, 4),
            "precision_at_5": round(p5, 4),
            "direct_precision_at_5": round(dp5, 4),
            "mrr": round(mrr, 4),
            "ndcg_at_5": round(ndcg, 4)
        }

        question_results.append(result)

        print(f"{question_id}")
        print(f"  Precision@1:          {p1:.4f}")
        print(f"  Precision@3:          {p3:.4f}")
        print(f"  Precision@5:          {p5:.4f}")
        print(f"  Direct Precision@5:   {dp5:.4f}")
        print(f"  MRR:                  {mrr:.4f}")
        print(f"  nDCG@5:               {ndcg:.4f}")
        print()

    count = len(question_results)

    metrics = [
        "precision_at_1",
        "precision_at_3",
        "precision_at_5",
        "direct_precision_at_5",
        "mrr",
        "ndcg_at_5"
    ]

    overall = {}

    for metric in metrics:

        average = sum(
            result[metric] for result in question_results
        ) / count

        overall[metric] = round(average, 4)

    report = {
        "total_questions": count,
        "total_passages": len(passages),
        "relevance_labels": {
            "0": "Irrelevant",
            "1": "Partially relevant",
            "2": "Directly relevant"
        },
        "overall_metrics": overall,
        "question_results": question_results
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("========== OVERALL RESULTS ==========\n")

    for metric, value in overall.items():
        print(f"{metric}: {value:.4f}")

    print("\n========== EVALUATION COMPLETED ==========")
    print(f"Questions: {count}")
    print(f"Passages: {len(passages)}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
