
import chromadb
from pathlib import Path


class VectorStore:

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "aws_knowledge"
    ):
        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB initialized successfully!")

    def add_chunks(self, chunks, embeddings):

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        ids = [
            f"{chunk['source']}__p{chunk['page']}__c{chunk['chunk_id']}"
            for chunk in chunks
        ]

        documents = [chunk["text"] for chunk in chunks]

        metadatas = [
            {
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings.tolist()
        )

        print(f"Stored {len(chunks)} chunks in ChromaDB.")

    def get_collection_count(self):
        return self.collection.count()

    def search(self, query_embedding, top_k: int = 5):

        collection_count = self.collection.count()
        if collection_count == 0 or top_k <= 0:
            return []

        results = self.collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=min(
                top_k,
                collection_count
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        search_results = []

        for i in range(len(results["documents"][0])):

            search_results.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "page": results["metadatas"][0][i]["page"],
                "chunk_id": results["metadatas"][0][i]["chunk_id"],
                "distance": results["distances"][0][i]
            })

        return search_results
