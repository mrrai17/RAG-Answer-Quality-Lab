
from pathlib import Path
from pypdf import PdfReader


def load_documents(data_dir="data/documents"):
    documents = []
    data_path = Path(data_dir)

    for file_path in data_path.iterdir():

        if file_path.suffix.lower() == ".txt":
            text = file_path.read_text(encoding="utf-8")

        elif file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        else:
            continue

        if text.strip():
            documents.append({
                "text": text,
                "source": file_path.name
            })

    return documents


if __name__ == "__main__":
    docs = load_documents()

    print(f"Total documents loaded: {len(docs)}")

    for doc in docs:
        print(f"Loaded: {doc['source']}")
