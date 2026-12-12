
import json
import csv
import re
from pathlib import Path
from collections import Counter

from src.rag_pipeline import RAGPipeline


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "and", "or",
    "that", "this", "it", "by", "from", "as",
    "with", "without", "using", "their", "its",
    "can", "be", "has", "have", "which"
}


def tokenize(text):
    """Convert text into lowercase content words."""

    words = re.findall(r"\b[a-z0-9]+\b", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


def calculate_reference_f1(generated_answer, expected_answer):
    """Calculate token-level F1 against the reference answer."""

    generated_tokens = Counter(tokenize(generated_answer))
    expected_tokens = Counter(tokenize(expected_answer))

    if not generated_tokens or not expected_tokens:
        return 0.0

    common_tokens = generated_tokens & expected_tokens
    overlap = sum(common_tokens.values())

    precision = overlap / sum(generated_tokens.values())
    recall = overlap / sum(expected_tokens.values())

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def calculate_context_support(generated_answer, context):
    """Calculate lexical overlap with retrieved context."""

    answer_tokens = set(tokenize(generated_answer))
    context_tokens = set(tokenize(context))

    if not answer_tokens:
        return 0.0

    supported_tokens = answer_tokens & context_tokens

    return len(supported_tokens) / len(answer_tokens)


def calculate_key_fact_coverage(
    generated_answer,
    key_facts,
    match_threshold=0.80
):
    """
    Calculate key-fact coverage using token overlap.

    A fact is considered matched when at least 80% of
    its content words appear in the generated answer.
    """

    if not key_facts:
        return 0.0, [], []

    answer_tokens = set(tokenize(generated_answer))

    matched_facts = []
    missing_facts = []

    for fact in key_facts:

        fact_tokens = set(tokenize(fact))

        if not fact_tokens:
            missing_facts.append(fact)
            continue

        matching_tokens = fact_tokens & answer_tokens

        fact_coverage = (
            len(matching_tokens) / len(fact_tokens)
        )

        if fact_coverage >= match_threshold:
            matched_facts.append(fact)
        else:
            missing_facts.append(fact)

    coverage = len(matched_facts) / len(key_facts)

    return coverage, matched_facts, missing_facts


def evaluate_rag():

    questions_path = Path(
        "data/test_questions/test_questions.json"
    )

    with open(questions_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        print("No evaluation questions found.")
        return

    print("Initializing RAG pipeline...")

    rag = RAGPipeline()
    rag.build_index()

    total_questions = len(questions)
    successful_hits = 0

    evaluation_results = []

    print("\n========== RAG ANSWER QUALITY EVALUATION ==========\n")

    for i, item in enumerate(questions, start=1):

        question = item["question"]
        expected_answer = item["expected_answer"]
        expected_source = item.get("expected_source", "")
        key_facts = item.get("key_facts", [])

        retrieved_results = rag.retrieve(
            question,
            top_k=3
        )

        retrieved_sources = [
            result["source"]
            for result in retrieved_results
        ]

        retrieval_hit = (
            expected_source in retrieved_sources
            if expected_source
            else bool(retrieved_results)
        )

        if retrieval_hit:
            successful_hits += 1

        if retrieved_results:

            best_context = retrieved_results[0]["text"]

            generated_answer = rag.answer_generator.generate_answer(
                question,
                best_context
            )

        else:
            best_context = ""
            generated_answer = "No relevant context retrieved."

        reference_f1 = calculate_reference_f1(
            generated_answer,
            expected_answer
        )

        context_support = calculate_context_support(
            generated_answer,
            best_context
        )

        key_fact_coverage, matched_facts, missing_facts = (
            calculate_key_fact_coverage(
                generated_answer,
                key_facts
            )
        )

        result = {
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "expected_source": expected_source,
            "retrieved_sources": ", ".join(retrieved_sources),
            "retrieval_hit": retrieval_hit,
            "answer_reference_f1": round(reference_f1, 4),
            "context_token_support": round(context_support, 4),
            "key_fact_coverage": round(key_fact_coverage, 4),
            "matched_key_facts": " | ".join(matched_facts),
            "missing_key_facts": " | ".join(missing_facts)
        }

        evaluation_results.append(result)

        print(f"Question {i}: {question}")
        print(f"Generated answer: {generated_answer}")
        print(f"Retrieved sources: {retrieved_sources}")
        print(f"Retrieval hit: {retrieval_hit}")
        print(f"Reference answer F1: {reference_f1:.4f}")
        print(f"Context token support: {context_support:.4f}")
        print(f"Key-fact coverage: {key_fact_coverage:.2%}")
        print(f"Matched key facts: {matched_facts}")
        print(f"Missing key facts: {missing_facts}")
        print("-" * 60)

    retrieval_hit_rate = (
        successful_hits / total_questions
    ) * 100

    average_reference_f1 = sum(
        result["answer_reference_f1"]
        for result in evaluation_results
    ) / total_questions

    average_context_support = sum(
        result["context_token_support"]
        for result in evaluation_results
    ) / total_questions

    average_key_fact_coverage = sum(
        result["key_fact_coverage"]
        for result in evaluation_results
    ) / total_questions

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    csv_path = results_dir / "evaluation_results.csv"

    fieldnames = [
        "question",
        "expected_answer",
        "generated_answer",
        "expected_source",
        "retrieved_sources",
        "retrieval_hit",
        "answer_reference_f1",
        "context_token_support",
        "key_fact_coverage",
        "matched_key_facts",
        "missing_key_facts"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(evaluation_results)

    summary_path = results_dir / "evaluation_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Questions", total_questions])
        writer.writerow([
            "Retrieval Hit Rate (%)",
            round(retrieval_hit_rate, 2)
        ])
        writer.writerow([
            "Average Answer Reference F1",
            round(average_reference_f1, 4)
        ])
        writer.writerow([
            "Average Context Token Support",
            round(average_context_support, 4)
        ])
        writer.writerow([
            "Average Key-Fact Coverage (%)",
            round(average_key_fact_coverage * 100, 2)
        ])

    print("\n========== FINAL EVALUATION SUMMARY ==========")

    print(f"Total questions: {total_questions}")
    print(f"Retrieval Hit Rate: {retrieval_hit_rate:.2f}%")
    print(f"Average Answer Reference F1: {average_reference_f1:.4f}")
    print(f"Average Context Token Support: {average_context_support:.4f}")
    print(
        f"Average Key-Fact Coverage: "
        f"{average_key_fact_coverage * 100:.2f}%"
    )

    print(f"\nDetailed results saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    evaluate_rag()
