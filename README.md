# RAG Answer Quality Lab

A local Retrieval-Augmented Generation (RAG) application that answers questions from a collection of documents and evaluates retrieval performance and answer quality.

## Project Overview

RAG Answer Quality Lab allows users to ask questions about Python, Artificial Intelligence, and Machine Learning.

The application retrieves relevant document chunks using semantic search and generates answers using a locally running language model.

It also includes an evaluation framework to measure retrieval performance and answer quality.

## Features

- Load and process TXT and PDF documents.
- Split documents into overlapping text chunks.
- Generate text embeddings using Sentence Transformers.
- Store and search embeddings using FAISS.
- Retrieve relevant source documents.
- Generate answers using FLAN-T5-small.
- Use an extractive fallback for incomplete answers.
- Interactive question-answering interface using Streamlit.
- Evaluate retrieval and generated answers.
- Export detailed evaluation results to CSV files.
- Identify missing key facts in generated answers.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| FLAN-T5-small | Answer generation |
| Streamlit | User interface |
| PyPDF | PDF document loading |
| Pandas | Data handling |
| CSV | Evaluation result storage |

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
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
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

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

The first execution downloads the required public AI models. An internet connection is needed for the initial model download.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Enter a question and click **Generate Answer** to receive an answer with its retrieved source documents.

## Run the Evaluation

Execute:

```bash
python -m evaluation.evaluate_rag
```

The evaluation script measures:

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

**Note:** These results are preliminary and based on only ten manually prepared questions. They should not be interpreted as proof of general RAG performance or factual faithfulness.

The evaluation metrics use lexical matching and have limitations when answers use different wording.

## Evaluation Output Files

The evaluation script generates:

- `results/evaluation_results.csv` – Detailed question-wise results, generated answers, retrieved sources, and matched or missing key facts.
- `results/evaluation_summary.csv` – Overall evaluation metrics.

## Failure Analysis

The failure analysis report is available at:

`reports/failure_analysis.md`

It describes incomplete answers, missing technical details, evaluation limitations, and potential improvements.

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

RAG Answer Quality Lab demonstrates a local RAG pipeline that combines document retrieval, language-model-based answer generation, an interactive interface, and an evaluation framework.

The project focuses not only on generating answers but also on identifying retrieval and answer-quality limitations.

---

**Developed as an AI/ML learning project.**