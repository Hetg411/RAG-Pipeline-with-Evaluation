"""Run an interactive retrieval-augmented question-answering loop."""

import logging

from chromadb.errors import NotFoundError

from src.embeddings.embedding_model import create_embedding_model
from src.generation.generator import create_gemini_model, generate_answer
from src.retrieval.retriever import retrieve_documents
from src.vectorstore.chroma_store import connect_to_chroma


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Initialize the LLM once, before the user starts asking questions.
    try:
        llm = create_gemini_model()
    except ValueError as error:
        logging.error("%s", error)
        return

    try:
        # Connect once; each question reuses the same embedding model and collection.
        embedding_model = create_embedding_model()
        vector_store = connect_to_chroma(
            embedding_model,
            create_collection_if_not_exists=False,
        )
    except NotFoundError as error:
        logging.error("The existing Chroma collection was not found: %s", error)
        return

    print("Ask a question to search the stored document chunks.")
    print("Enter 'exit' or 'quit' when you are finished.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "exit" or question.lower() == "quit":
            print("Goodbye.")
            break

        if not question:
            print("Please enter a question.")
            continue

        # Retrieve the three closest chunks and pass their Documents to Gemini.
        results = retrieve_documents(question, vector_store, k=3)
        retrieved_documents = []
        for result in results:
            document = result[0]
            retrieved_documents.append(document)

        answer = generate_answer(question, retrieved_documents, llm)
        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
