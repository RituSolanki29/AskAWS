
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.embedding import EmbeddingModel

model = EmbeddingModel()

sample_texts = [
    "Amazon EC2 is a scalable cloud computing service.",
    "AWS Identity and Access Management controls user permissions.",
    "Amazon S3 provides object storage."
]

embeddings = model.generate_embeddings(sample_texts)

print("\n========== EMBEDDING RESULTS ==========")

print("Number of sentences:", len(sample_texts))
print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])

print("\nFirst embedding preview:")
print(embeddings[0][:10])
