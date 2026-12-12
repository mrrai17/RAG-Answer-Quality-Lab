
# RAG Answer Quality Lab – Failure Analysis Report

## 1. Project Overview

RAG Answer Quality Lab is a Retrieval-Augmented Generation (RAG) application designed to answer questions using a collection of 20 documents related to Python, Artificial Intelligence, and Machine Learning.

The project uses:

- Python for application development
- Sentence Transformers (`all-MiniLM-L6-v2`) for text embeddings
- FAISS for vector similarity search
- FLAN-T5-small for answer generation
- Streamlit for the user interface
- Custom evaluation metrics for measuring retrieval and answer quality

## 2. Evaluation Setup

The evaluation was performed using:

| Item | Value |
|---|---:|
| Total documents | 20 |
| Total text chunks | 41 |
| Test questions | 10 |
| Retrieved documents per question | Top 3 |
| Answer generation model | FLAN-T5-small |

Each test question contains:
- An expected answer
- An expected source document
- A list of predefined key facts

## 3. Evaluation Results

The latest evaluation produced the following results:

| Metric | Result |
|---|---:|
| Total Questions | 10 |
| Retrieval Hit Rate | 100.00% |
| Average Answer Reference F1 | 0.4842 |
| Average Context Token Support | 1.0000 |
| Average Key-Fact Coverage | 72.50% |

### Metric Interpretation

**Retrieval Hit Rate – 100%**

The expected source document was found among the top three retrieved documents for all ten test questions.

This indicates successful retrieval on the current test set, but does not establish retrieval performance on a larger or more diverse dataset.

**Answer Reference F1 – 0.4842**

This metric compares generated answers with expected answers using token overlap.

Some generated answers are longer or use different wording from the reference answers, which can reduce the score even when the answer is relevant.

**Context Token Support – 1.0000**

All generated answer tokens were found in the retrieved context according to the current lexical-overlap calculation.

This is only a lexical heuristic. It does not prove that every generated statement is factually supported.

**Key-Fact Coverage – 72.50%**

This metric measures how many predefined key facts were detected in generated answers using token overlap with an 80% matching threshold.

It is an approximate measure and can incorrectly match facts that share words without expressing the same meaning.

## 4. Identified Failures

### 4.1 Incomplete Answers

Some generated answers do not include every important fact.

Examples:
- The supervised learning answer did not match the expected output-label fact.
- The unsupervised learning answer did not receive credit for hidden patterns and the absence of predefined output labels.

### 4.2 Missing Technical Details

The Vector Database answer explained storage and embeddings but did not adequately cover similarity measures and vector searching.

### 4.3 Different Terminology

The Feature Engineering answer used the phrase "input variables" instead of "input features."

The current key-fact evaluator does not recognize every equivalent expression.

### 4.4 Exactness Limitations in Evaluation

Token-based matching is more flexible than exact phrase matching, but it still cannot reliably understand sentence meaning or context.

For example, matching individual words does not necessarily mean that a complete fact has been communicated correctly.

## 5. Improvements Made

The following improvements were implemented during development:

1. Added a local answer-generation model using FLAN-T5-small.
2. Improved answer prompts to encourage complete explanations.
3. Added an extractive fallback when generated answers are incomplete.
4. Updated vector retrieval to return unique source documents.
5. Added answer reference F1 evaluation.
6. Added context token support evaluation.
7. Added predefined key facts for each test question.
8. Improved key-fact matching from exact phrase matching to token-based matching.

The key-fact coverage increased from 44.17% to 72.50% after changing the matching method.

This improvement reflects a change in evaluation methodology, not necessarily an improvement in generated answers.

## 6. Limitations

- The evaluation currently uses only ten manually prepared questions.
- The document collection contains only twenty documents.
- Retrieval hit rate checks whether an expected source appears in the top three results.
- Token-based F1 does not fully measure semantic answer quality.
- Context token support does not prove factual faithfulness.
- Key-fact coverage is a lexical heuristic and may produce false matches or miss valid paraphrases.
- FLAN-T5-small may generate incomplete answers for some questions.

## 7. Future Improvements

Potential future improvements include:

1. Increase the number and diversity of test questions.
2. Improve answer generation to include all required facts.
3. Use semantic similarity for key-fact evaluation.
4. Introduce human evaluation of answer correctness.
5. Test retrieval using more documents and different query types.
6. Evaluate whether generated claims are actually supported by retrieved context.

## 8. Conclusion

The current RAG application successfully retrieves the expected source document for all ten test questions.

However, answer completeness and evaluation reliability still need improvement.

The latest key-fact coverage is 72.50%, while the average answer reference F1 is 0.4842.

The project demonstrates a working local RAG pipeline and a basic evaluation framework. Its current results should be treated as preliminary because the test dataset is small and the evaluation metrics rely on lexical matching.
