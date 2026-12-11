"""Evaluate generated RAG answers using Gemini as an LLM judge."""

import json
from pathlib import Path
from typing import Any

from chromadb.errors import NotFoundError

from src.embeddings.embedding_model import create_embedding_model
from src.generation.generator import create_gemini_model, generate_answer
from src.retrieval.retriever import retrieve_documents
from src.vectorstore.chroma_store import connect_to_chroma

TOP_K = 3
DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "evaluation_dataset.json"
)


def load_evaluation_dataset() -> list[dict[str, Any]]:
    """Load the evaluation questions and ground-truth answers."""
    with DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    if not isinstance(dataset, list):
        raise ValueError("The evaluation dataset must contain a JSON list.")

    for record_number, record in enumerate(dataset, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Dataset record {record_number} must be a JSON object.")
        if not isinstance(record.get("question"), str):
            raise ValueError(f"Dataset record {record_number} has no valid question.")
        if not isinstance(record.get("ground_truth"), str):
            raise ValueError(
                f"Dataset record {record_number} has no valid ground_truth."
            )

    return dataset


def build_context(retrieved_documents: list[Any]) -> str:
    """Convert retrieved LangChain Documents into readable context text."""
    context = ""

    for index, document in enumerate(retrieved_documents, start=1):
        source = document.metadata.get("source", "Unknown")
        context += f"\n[Retrieved chunk {index}; source: {source}]\n"
        context += document.page_content
        context += "\n"

    return context


def parse_judge_response(response_text: str) -> dict[str, Any]:
    """Parse the judge's JSON response and validate its three scores."""
    cleaned_text = response_text.strip()

    # Accept an optional Markdown JSON code fence without changing the JSON itself.
    if cleaned_text.startswith("```"):
        lines = cleaned_text.splitlines()
        if len(lines) >= 3:
            cleaned_text = "\n".join(lines[1:-1]).strip()

    try:
        judge_result = json.loads(cleaned_text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The Gemini judge returned invalid JSON: {error}") from error

    if not isinstance(judge_result, dict):
        raise ValueError("The Gemini judge response must be a JSON object.")

    score_names = ["correctness", "faithfulness", "relevance"]
    for score_name in score_names:
        score = judge_result.get(score_name)
        if not isinstance(score, int) or isinstance(score, bool):
            raise ValueError(
                f"The Gemini judge returned a non-integer {score_name} score."
            )
        if score < 1 or score > 5:
            raise ValueError(
                f"The Gemini judge returned {score_name} outside the range 1 to 5."
            )

    feedback = judge_result.get("feedback")
    if not isinstance(feedback, str):
        raise ValueError("The Gemini judge response must contain a text feedback field.")

    return judge_result


def judge_answer(
    question: str,
    context: str,
    generated_answer: str,
    ground_truth: str,
    llm: Any,
) -> dict[str, Any]:
    """Ask Gemini to score one generated answer with a 1-to-5 scale."""
    judge_prompt = (
        "You are an answer evaluator for a retrieval-augmented generation system.\n"
        "Judge the generated answer using only the information below.\n"
        "Use a 1-to-5 integer score for each dimension:\n"
        "1 = poor, 2 = weak, 3 = acceptable, 4 = good, 5 = excellent.\n\n"
        "Correctness: Does the generated answer match the ground-truth answer?\n"
        "Faithfulness: Is the generated answer supported by the retrieved context?\n"
        "Relevance: Does the generated answer directly answer the user's question?\n"
        "For unavailable ground truths, an answer that clearly says the information "
        "is unavailable can be correct and faithful if the context does not contain it.\n"
        "Do not give a score outside 1 to 5.\n"
        "Return valid JSON only, with exactly these keys:\n"
        "{"
        "\"correctness\": 1, "
        "\"faithfulness\": 1, "
        "\"relevance\": 1, "
        "\"feedback\": \"brief explanation\""
        "}\n\n"
        f"Question:\n{question}\n\n"
        f"Ground truth:\n{ground_truth}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"Generated answer:\n{generated_answer}\n"
    )

    response = llm.invoke(judge_prompt)
    response_text = response.text
    if not isinstance(response_text, str):
        response_text = str(response_text)

    return parse_judge_response(response_text)


def evaluate_answers(dataset: list[dict[str, Any]], vector_store: Any, llm: Any) -> None:
    """Generate and judge one answer for each evaluation question."""
    correctness_total = 0
    faithfulness_total = 0
    relevance_total = 0
    evaluated_count = 0
    individual_results: list[dict[str, Any]] = []

    for question_number, record in enumerate(dataset, start=1):
        question = record["question"]
        ground_truth = record["ground_truth"]

        results = retrieve_documents(question, vector_store, k=TOP_K)
        retrieved_documents = []
        for document, distance_score in results:
            retrieved_documents.append(document)

        context = build_context(retrieved_documents)
        generated_answer = generate_answer(question, retrieved_documents, llm)

        try:
            judge_result = judge_answer(
                question,
                context,
                generated_answer,
                ground_truth,
                llm,
            )
        except ValueError as error:
            print(f"\nQuestion {question_number}: {question}")
            print("Judge evaluation failed.")
            print(str(error))
            continue

        correctness = judge_result["correctness"]
        faithfulness = judge_result["faithfulness"]
        relevance = judge_result["relevance"]
        feedback = judge_result["feedback"]

        correctness_total += correctness
        faithfulness_total += faithfulness
        relevance_total += relevance
        evaluated_count += 1

        individual_results.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": generated_answer,
                "correctness": correctness,
                "faithfulness": faithfulness,
                "relevance": relevance,
                "feedback": feedback,
            }
        )

        print(f"\nQuestion {question_number}: {question}")
        print(f"Ground truth: {ground_truth}")
        print(f"Generated answer: {generated_answer}")
        print(f"Correctness: {correctness}/5")
        print(f"Faithfulness: {faithfulness}/5")
        print(f"Relevance: {relevance}/5")
        print(f"Feedback: {feedback}")

    if len(dataset) == 0:
        print("The evaluation dataset contains no questions.")
        return

    print("\n--- Average answer-evaluation scores ---")
    if evaluated_count == 0:
        print("No answers were successfully evaluated.")
        return

    print(f"Average correctness: {correctness_total / evaluated_count:.2f}/5")
    print(f"Average faithfulness: {faithfulness_total / evaluated_count:.2f}/5")
    print(f"Average relevance: {relevance_total / evaluated_count:.2f}/5")


def main() -> None:
    """Initialize shared RAG and judge resources, then evaluate all questions."""
    try:
        dataset = load_evaluation_dataset()
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not load answer evaluation dataset: {error}")
        return

    if len(dataset) == 0:
        print("The evaluation dataset contains no questions.")
        return

    try:
        llm = create_gemini_model()
    except ValueError as error:
        print(str(error))
        return

    embedding_model = create_embedding_model()
    try:
        vector_store = connect_to_chroma(
            embedding_model,
            create_collection_if_not_exists=False,
        )
    except NotFoundError as error:
        print(f"The existing Chroma collection could not be opened: {error}")
        return

    evaluate_answers(dataset, vector_store, llm)


if __name__ == "__main__":
    main()
