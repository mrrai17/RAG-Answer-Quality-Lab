
from src.document_loader import load_documents
from src.text_chunker import split_text
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from src.answer_generator import AnswerGenerator


class RAGPipeline:

    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()
        self.answer_generator = AnswerGenerator()
        self.vector_store = None
        self.chunks = []

    def build_index(self):

        documents = load_documents()

        if not documents:
            raise ValueError("No documents found in data/documents.")

        print(f"Loaded {len(documents)} documents.")

        self.chunks = split_text(documents)

        if not self.chunks:
            raise ValueError("No text chunks were created.")

        print(f"Created {len(self.chunks)} chunks.")

        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.embedding_generator.generate_embeddings(texts)

        dimension = embeddings.shape[1]

        self.vector_store = VectorStore(dimension)
        self.vector_store.add_documents(embeddings, self.chunks)

        print("Vector index built successfully.")

    def retrieve(self, question, top_k=3):

        if self.vector_store is None:
            raise ValueError("Build the index before searching.")

        query_embedding = self.embedding_generator.generate_embeddings(
            [question]
        )

        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

    def answer_question(self, question, top_k=3):

        retrieved_results = self.retrieve(question, top_k)

        if not retrieved_results:
            raise ValueError("No relevant documents were retrieved.")

        print("\n========== RETRIEVED CONTEXT ==========")

        for result in retrieved_results:
            print("\nSource:", result["source"])
            print(result["text"])

        # Use the most relevant retrieved document for generation
        best_context = retrieved_results[0]["text"]

        answer = self.answer_generator.generate_answer(
            question,
            best_context
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                result["source"] for result in retrieved_results
            ]
        }


if __name__ == "__main__":

    rag = RAGPipeline()
    rag.build_index()

    question = "What is Machine Learning?"

    result = rag.answer_question(question)

    print("\n========== FINAL ANSWER ==========")
    print("Question:", result["question"])
    print("Generated Answer:", result["answer"])
    print("Retrieved Sources:", result["sources"])
