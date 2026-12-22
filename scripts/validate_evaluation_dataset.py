import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval" / "evaluation_dataset.json"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"


def validate_dataset():
    print("\n========== ASKAWS DATASET VALIDATION ==========\n")

    if not DATASET_PATH.exists():
        print("ERROR: Evaluation dataset not found.")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        print("ERROR: Dataset must contain a JSON list.")
        return

    errors = []
    seen_ids = set()

    for index, item in enumerate(dataset, start=1):

        required_fields = ["id", "question", "expected_topics", "source"]

        for field in required_fields:
            if field not in item:
                errors.append(f"Entry {index}: Missing field '{field}'")

        if "id" in item:
            if item["id"] in seen_ids:
                errors.append(f"Entry {index}: Duplicate ID {item['id']}")
            seen_ids.add(item["id"])

        if not isinstance(item.get("question"), str) or not item.get("question", "").strip():
            errors.append(f"Entry {index}: Invalid question")

        topics = item.get("expected_topics")

        if not isinstance(topics, list) or not topics:
            errors.append(f"Entry {index}: expected_topics must be a non-empty list")

        source = item.get("source")

        if not isinstance(source, str) or not source.strip():
            errors.append(f"Entry {index}: Invalid source filename")
        elif not (RAW_DATA_PATH / source).exists():
            errors.append(f"Entry {index}: Source PDF not found: {source}")

    print(f"Total evaluation questions: {len(dataset)}")
    print(f"Unique question IDs: {len(seen_ids)}")

    if errors:
        print("\nVALIDATION FAILED:\n")
        for error in errors:
            print(f"- {error}")
    else:
        print("\nVALIDATION SUCCESSFUL!")
        print("All questions have valid fields.")
        print("All referenced PDF files exist.")
        print("\nEvaluation dataset is ready for the next stage.")


if __name__ == "__main__":
    validate_dataset()