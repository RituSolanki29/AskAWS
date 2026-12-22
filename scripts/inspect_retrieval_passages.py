
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = PROJECT_ROOT / "eval" / "retrieval_evaluation_report.json"


def main():

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    print("\n========== RETRIEVED PASSAGE INSPECTION ==========\n")

    for item in report["detailed_results"]:

        print("\n" + "=" * 80)
        print(f"QUESTION {item['id']}: {item['question']}")
        print(f"EXPECTED SOURCE: {item['expected_source']}")

        passages = item.get("retrieved_passages", {}).get(
            "reranker", []
        )

        for rank, passage in enumerate(passages[:3], start=1):

            print(f"\n--- RANK {rank} ---")
            print(f"Source: {passage['source']}")
            print(f"Page: {passage['page']}")
            print(f"Score: {passage.get('score')}")

            print("\nPASSAGE:")
            print(passage.get("text", ""))

    print("\n========== INSPECTION COMPLETED ==========\n")


if __name__ == "__main__":
    main()
