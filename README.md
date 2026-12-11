# RAG Pipeline with Evaluation

An end-to-end Retrieval-Augmented Generation (RAG) pipeline that retrieves relevant information from documents and generates context-aware answers using Google Gemini. The project also incorporates retrieval evaluation metrics and LLM-as-a-Judge for evaluating generated answers.

## Overview

Large Language Models (LLMs) may generate inaccurate information when answering questions about domain-specific or unfamiliar data.

Retrieval-Augmented Generation addresses this limitation by retrieving relevant information from an external knowledge base and providing it to the LLM as context before generating an answer.

This project implements a RAG pipeline from document ingestion to answer generation, along with an evaluation system to measure retrieval effectiveness and answer quality.

## Features

- Document loading and preprocessing
- Recursive text chunking with overlapping context
- Semantic embeddings using Hugging Face
- Persistent vector storage using ChromaDB
- Similarity-based Top-K retrieval
- Context-aware answer generation using Google Gemini
- Retrieval evaluation using standard information retrieval metrics
- Answer evaluation using LLM-as-a-Judge
- Ground-truth-based evaluation dataset
- Handling of unanswerable questions
- Modular project architecture

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline orchestration |
| Hugging Face | Embedding model integration |
| all-MiniLM-L6-v2 | Text embedding generation |
| ChromaDB | Vector storage and similarity search |
| Google Gemini 2.5 Flash | Answer generation and evaluation |
| python-dotenv | Environment variable management |
| unittest | Unit testing |

## System Architecture

```mermaid
flowchart TD
    A[Source Documents] --> B[Document Loader]
    B --> C[Text Chunking]
    C --> D[Embedding Model]
    D --> E[(ChromaDB)]

    F[User Question] --> G[Query Embedding]
    G --> H[Similarity Search]
    E --> H
    H --> I[Top-K Relevant Chunks]
    I --> J[Context and Question]
    F --> J
    J --> K[Gemini LLM]
    K --> L[Generated Answer]

    I --> M[Retrieval Evaluation]
    N[Evaluation Dataset] --> M

    L --> O[LLM-as-a-Judge]
    I --> O
    N --> O
    O --> P[Answer Evaluation Scores]
```

## How the RAG Pipeline Works

### 1. Document Ingestion

Text documents are loaded from the local knowledge base using LangChain document loaders.

### 2. Text Chunking

Documents are divided into smaller, overlapping chunks using `RecursiveCharacterTextSplitter`.

Chunking configuration:

- Chunk size: 500 characters
- Chunk overlap: 100 characters

Overlapping chunks help preserve contextual information across chunk boundaries.

### 3. Embedding Generation

Each text chunk is converted into a 384-dimensional vector using the following sentence-transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

These embeddings represent the semantic meaning of the text.

### 4. Vector Storage

Document embeddings, original text, and associated metadata are stored in a persistent ChromaDB collection.

Each chunk contains a document identifier that associates it with its original source document.

### 5. Information Retrieval

When a user submits a question:

1. The question is converted into an embedding.
2. ChromaDB performs similarity search against stored embeddings.
3. The top 3 relevant chunks are retrieved.
4. The retrieved chunks are used to construct the context for answer generation.

### 6. Answer Generation

The retrieved context and user question are passed to Google Gemini.

The model is instructed to generate an answer based on the available context and acknowledge when insufficient information is available.

## Evaluation Framework

The project evaluates the RAG pipeline at two levels:

- Retrieval Evaluation
- Answer Evaluation

### Retrieval Evaluation

Retrieval evaluation measures how effectively the system retrieves relevant information from the knowledge base.

The following metrics are implemented:

| Metric | Description |
|---|---|
| Precision@K | Measures the proportion of retrieval slots containing unique relevant documents. |
| Recall@K | Measures the proportion of relevant source documents successfully retrieved. |
| MRR | Measures the reciprocal rank of the first relevant result. |
| NDCG@K | Measures ranking quality by assigning greater importance to relevant results appearing earlier. |

The evaluation is performed using a dataset containing questions, relevant document identifiers, and ground-truth answers.

Since multiple retrieved chunks may belong to the same source document, duplicate document identifiers are removed while preserving their first-occurrence order.

Precision@K retains the original retrieval cutoff as its denominator, treating duplicate retrieval slots as redundant at the document level.

### Retrieval Evaluation Results

The following results were obtained using Top-K = 3:

| Metric | Average Score |
|---|---:|
| Precision@3 | 0.2667 |
| Recall@3 | 0.8000 |
| MRR | 0.8000 |
| NDCG@3 | 0.8000 |

The evaluation dataset includes both answerable and unanswerable questions. Unanswerable questions receive zero for retrieval metrics under the current evaluation convention.

These results provide a baseline for future retrieval improvements.

### Answer Evaluation

Answer evaluation uses the LLM-as-a-Judge approach to assess the quality of generated answers.

The evaluator receives:

- Original question
- Retrieved context
- Generated answer
- Ground-truth answer

The generated answer is evaluated across three dimensions:

| Dimension | Description |
|---|---|
| Correctness | Whether the generated answer agrees with the ground-truth answer. |
| Faithfulness | Whether factual claims are supported by the retrieved context. |
| Relevance | Whether the answer directly addresses the user's question. |

Each dimension is evaluated on a scale of 1 to 5, accompanied by an explanation.

The evaluation also considers whether the model appropriately acknowledges insufficient information instead of generating unsupported answers.

LLM-based evaluation provides useful quality indicators but may be subject to model bias and scoring variability.

## Evaluation Dataset

The evaluation dataset contains questions covering different knowledge-base documents, including intentionally unanswerable questions.

Each evaluation record follows a structure similar to:

```json
{
  "question": "Sample question",
  "relevant_document_ids": [
    "company_overview"
  ],
  "ground_truth": "Expected answer"
}
```

This dataset enables repeatable evaluation and comparison of different retrieval configurations.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hetg411/RAG-Pipeline-with-Evaluation.git
cd RAG-Pipeline-with-Evaluation
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory.

```env
GOOGLE_API_KEY=your_google_api_key
```

A Google Gemini API key can be obtained from [Google AI Studio](https://aistudio.google.com/).

Never commit your actual API key to version control.

### 5. Run the RAG pipeline

```bash
python main.py
```

The document embeddings and local vector database must be initialized before performing retrieval.

## Running Evaluation

### Retrieval Evaluation

```bash
python -m src.evaluation.evaluate_retrieval
```

### Answer Evaluation

```bash
python -m src.evaluation.evaluate_answers
```

### Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Key Technical Concepts

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation
- Semantic search
- Text embeddings
- Vector databases
- Document chunking strategies
- Similarity search
- Information retrieval metrics
- Prompt engineering
- LLM-as-a-Judge
- Hallucination detection through faithfulness evaluation
- Ground-truth-based evaluation

## Current Limitations

- The knowledge base and evaluation dataset are relatively small.
- Retrieval currently relies on dense vector similarity search.
- Evaluation results depend on chunking configuration and embedding quality.
- Document-level relevance does not guarantee that every retrieved chunk contains the required information.
- LLM-based evaluation may produce inconsistent scores.
- Retrieval evaluation does not independently measure the ability to reject unanswerable questions.

## Future Improvements

- Hybrid search using BM25 and dense embeddings
- Cross-encoder reranking
- Query rewriting and expansion
- Multi-query retrieval
- Hierarchical RAG
- Metadata-based filtering
- Chunk-level retrieval evaluation
- Similarity threshold-based retrieval
- Larger and more diverse evaluation datasets
- Comparison of different embedding models
- Automated evaluation reports
- Interactive user interface

## Author

**Het Gajjar**

B.Tech in Information and Communication Technology

Interested in Software Engineering, Artificial Intelligence, and building reliable AI-powered applications.

GitHub: [Hetg411](https://github.com/Hetg411)
