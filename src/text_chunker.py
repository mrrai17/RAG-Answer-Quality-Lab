
def split_text(documents, chunk_size=500, overlap=100):
    chunks = []

    for doc in documents:
        text = doc["text"]
        source = doc["source"]

        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "source": source
                })

            start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    sample_documents = [
        {
            "text": "This is a sample document for testing text chunking.",
            "source": "sample.txt"
        }
    ]

    result = split_text(sample_documents)

    print(f"Total chunks created: {len(result)}")
    print(result[0])
