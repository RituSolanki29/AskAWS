
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    PROJECT_ROOT / "eval" / "retrieval_evaluation_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "eval" / "passage_relevance_dataset.json"
)


def main():

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    annotations = []

    for item in report["detailed_results"]:

        passages = item.get(
            "retrieved_passages", {}
        ).get("reranker", [])

        for rank, passage in enumerate(passages, start=1):

            annotations.append({
                "question_id": item["id"],
                "question": item["question"],
                "rank": rank,
                "source": passage["source"],
                "page": passage["page"],
                "text": passage["text"],
                "reranker_score": passage.get("score"),

                # Fill this manually:
                # 0 = Irrelevant
                # 1 = Partially relevant
                # 2 = Directly relevant
                "relevance": None
            })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(annotations, file, indent=4, ensure_ascii=False)

    print("\n========== RELEVANCE DATASET CREATED ==========\n")
    print(f"Questions: {len(report['detailed_results'])}")
    print(f"Passages: {len(annotations)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
