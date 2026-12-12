
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts):
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings


if __name__ == "__main__":
    generator = EmbeddingGenerator()

    sample_texts = [
        "Machine Learning enables computers to learn from data.",
        "Deep Learning uses neural networks."
    ]

    embeddings = generator.generate_embeddings(sample_texts)

    print("Embedding shape:", embeddings.shape)
