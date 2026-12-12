
import faiss
import numpy as np


class VectorStore:

    def __init__(self, embedding_dimension):
        self.index = faiss.IndexFlatL2(embedding_dimension)
        self.chunks = []

    def add_documents(self, embeddings, chunks):
        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=3):
        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        # Search more chunks to find unique documents
        search_count = min(self.index.ntotal, top_k * 5)

        distances, indices = self.index.search(
            query_embedding,
            search_count
        )

        results = []
        seen_sources = set()

        for distance, index in zip(distances[0], indices[0]):
            if index == -1:
                continue

            chunk = self.chunks[index]
            source = chunk["source"]

            if source in seen_sources:
                continue

            seen_sources.add(source)

            results.append({
                "text": chunk["text"],
                "source": source,
                "distance": float(distance)
            })

            if len(results) == top_k:
                break

        return results


if __name__ == "__main__":
    print("Vector store module is ready.")
