# RAG Answer Quality Lab

An end-to-end **Retrieval-Augmented Generation (RAG)** application developed using Python. The system retrieves relevant information from documents, generates answers using a language model, and evaluates retrieval performance and answer quality.

The project focuses not only on generating answers but also on measuring their quality, identifying missing information, and analyzing areas for improvement.

## Project Screenshots

![RAG Answer Quality Lab](images/Screenshot%202026-12-12%20192352.png)

## Project Overview

RAG Answer Quality Lab allows users to ask questions about Python, Artificial Intelligence, and Machine Learning using a collection of knowledge documents.

It combines semantic search with language-model-based answer generation. An evaluation framework measures retrieval performance, answer quality, context support, and key-fact coverage.

## Key Features

- **Document Processing:** Loads and processes TXT and PDF documents.
- **Text Chunking:** Splits documents into overlapping text chunks.
- **Text Embeddings:** Generates embeddings using Sentence Transformers.
- **Vector Search:** Stores and retrieves embeddings using FAISS.
- **Answer Generation:** Uses FLAN-T5-small to generate answers.
- **Extractive Fallback:** Provides an extractive fallback for incomplete answers.
- **Interactive Interface:** Provides a question-answering interface using Streamlit.
- **Quality Evaluation:** Evaluates retrieval performance and generated answers.
- **CSV Reports:** Exports detailed evaluation results and summary metrics.
- **Failure Analysis:** Identifies missing key facts and limitations in generated answers.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| FLAN-T5-small | Answer generation |
| Streamlit | User interface |
| PyPDF | PDF document loading |
| Pandas | Data handling |
| CSV | Evaluation result storage |

## System Workflow

1. Load documents from the data directory.
2. Split documents into overlapping text chunks.
3. Generate embeddings for the text chunks.
4. Store embeddings in the FAISS vector database.
5. Convert the user's question into an embedding.
6. Retrieve relevant document chunks using semantic search.
7. Generate an answer using FLAN-T5-small.
8. Evaluate retrieval and answer quality.
9. Export evaluation results into CSV files.

## Project Structure

```text
RAG-Answer-Quality-Lab/
│
├── data/
│   ├── documents/
│   └── test_questions/
│       └── test_questions.json
│
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embedding_generator.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   └── answer_generator.py
│
├── evaluation/
│   └── evaluate_rag.py
│
├── results/
│   ├── evaluation_results.csv
│   └── evaluation_summary.csv
│
├── reports/
│   └── failure_analysis.md
│
├── images/
│   └── Screenshot 2026-12-12 192352.png
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mrrai17/RAG-Answer-Quality-Lab.git
cd RAG-Answer-Quality-Lab
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

An internet connection is required initially to download the required public AI models.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Enter a question and click **Generate Answer** to receive an answer along with its retrieved source documents.

## Run the Evaluation

Execute the evaluation script:

```bash
python -m evaluation.evaluate_rag
```

The evaluation framework measures:

- **Retrieval Hit Rate:** Checks whether the expected source document appears among the top three retrieved documents.
- **Answer Reference F1:** Measures token overlap between generated and expected answers.
- **Context Token Support:** Measures lexical overlap between generated answers and retrieved context.
- **Key-Fact Coverage:** Measures how many predefined key facts are detected using token overlap.

## Evaluation Results

Latest evaluation results on the current test dataset:

| Metric | Result |
|---|---:|
| Total Documents | 20 |
| Total Text Chunks | 41 |
| Test Questions | 10 |
| Retrieval Hit Rate | 100.00% |
| Average Answer Reference F1 | 0.4842 |
| Average Context Token Support | 1.0000 |
| Average Key-Fact Coverage | 72.50% |

**Note:** These are preliminary results based on ten manually prepared questions. They do not establish general RAG performance or factual faithfulness. The evaluation metrics use lexical matching and have limitations when answers use different wording.

## Evaluation Reports

The project generates the following files:

- `results/evaluation_results.csv` – Detailed question-wise results, generated answers, retrieved sources, and matched or missing key facts.
- `results/evaluation_summary.csv` – Overall evaluation metrics.
- `reports/failure_analysis.md` – Analysis of incomplete answers, missing technical details, evaluation limitations, and potential improvements.

## Current Limitations

- The test dataset currently contains only ten questions.
- The document collection contains twenty documents.
- FLAN-T5-small may generate incomplete answers.
- Token-based metrics cannot fully understand semantic meaning.
- Context token support is not a true faithfulness metric.
- Key-fact coverage may miss valid paraphrases or incorrectly match unrelated wording.

## Future Improvements

- Expand the test dataset with more diverse questions.
- Improve answer completeness and accuracy.
- Introduce semantic similarity-based evaluation.
- Add human evaluation of generated answers.
- Test retrieval performance on larger document collections.
- Improve factual faithfulness evaluation.

## Conclusion

RAG Answer Quality Lab demonstrates an end-to-end local RAG pipeline combining document processing, semantic retrieval, language-model-based answer generation, an interactive interface, and an evaluation framework.

The project emphasizes the importance of evaluating generated answers rather than focusing only on answer generation.

---

**Project Type:** AI / Machine Learning / Natural Language Processing

**Developed as an AI/ML learning project.**

**Repository:** [RAG Answer Quality Lab](https://github.com/mrrai17/RAG-Answer-Quality-Lab)