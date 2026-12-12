
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class AnswerGenerator:

    def __init__(self):
        model_name = "google/flan-t5-small"

        print("Loading FLAN-T5-small model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        print("Answer generation model loaded successfully.")

    def extractive_fallback(self, question, context):
        """Select relevant sentences from the retrieved context."""

        sentences = re.split(r'(?<=[.!?])\s+', context.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        stop_words = {
            "what", "is", "are", "was", "were", "the", "a",
            "an", "of", "to", "in", "on", "for", "and",
            "or", "how", "why", "does", "do", "explain"
        }

        question_words = {
            word.lower()
            for word in re.findall(r"\b[a-zA-Z]+\b", question)
            if word.lower() not in stop_words
        }

        scored_sentences = []

        for index, sentence in enumerate(sentences):
            sentence_words = {
                word.lower()
                for word in re.findall(r"\b[a-zA-Z]+\b", sentence)
            }

            score = len(question_words & sentence_words)

            scored_sentences.append((index, score))

        if not sentences:
            return context.strip()

        # Find the sentence most relevant to the question.
        best_index = max(
            scored_sentences,
            key=lambda item: item[1]
        )[0]

        selected_indices = {best_index}

        # Include the next sentence if it explains a result,
        # consequence, or effect.
        consequence_terms = {
            "result", "results", "therefore", "consequently",
            "effect", "effects", "performance", "unseen",
            "poorly", "accuracy", "because", "causes",
            "leads", "outcome", "however"
        }

        for index in range(best_index + 1, len(sentences)):
            sentence_words = {
                word.lower()
                for word in re.findall(r"\b[a-zA-Z]+\b", sentences[index])
            }

            if sentence_words & consequence_terms:
                selected_indices.add(index)
                break

        # Include the next sentence as additional context
        # when no consequence sentence was identified.
        if len(selected_indices) == 1 and best_index + 1 < len(sentences):
            selected_indices.add(best_index + 1)

        return " ".join(
            sentences[index]
            for index in sorted(selected_indices)
        )

    def generate_answer(self, question, context):

        prompt = f"""
Answer the question using only the provided context.

Give a complete and meaningful answer.
For definition questions, explain the concept.
Include important characteristics and consequences.
If the context explains a cause and its effect,
include both in the answer.
Do not return only a heading.

Context:
{context}

Question:
{question}

Answer:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=5,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        # Detect missing consequences in the generated answer.
        context_lower = context.lower()
        answer_lower = answer.lower()

        consequence_terms = [
            "unseen data",
            "poorly",
            "performance",
            "as a result",
            "consequently"
        ]

        context_has_consequence = any(
            term in context_lower
            for term in consequence_terms
        )

        answer_has_consequence = any(
            term in answer_lower
            for term in consequence_terms
        )

        if (
            len(answer.split()) < 10
            or (context_has_consequence and not answer_has_consequence)
        ):
            print("Incomplete answer detected. Using context fallback.")

            answer = self.extractive_fallback(
                question,
                context
            )

        return answer


if __name__ == "__main__":

    generator = AnswerGenerator()

    question = "What is overfitting?"

    context = """
    Overfitting occurs when a Machine Learning model learns
    the training data too closely, including noise and
    unnecessary details. As a result, the model performs
    well on training data but poorly on unseen data.
    """

    answer = generator.generate_answer(question, context)

    print("\nQuestion:", question)
    print("Generated Answer:", answer)
