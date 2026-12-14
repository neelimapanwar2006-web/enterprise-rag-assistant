# Enterprise RAG Assistant

A local-first, role-aware Retrieval-Augmented Generation (RAG) system
designed to retrieve information from enterprise documents while
enforcing role-based access control.

The system combines semantic search, keyword search, and Reciprocal Rank
Fusion (RRF) to retrieve relevant information from internal company
documents. It also provides citation-based answers, access restrictions,
and evaluation capabilities.

## Key Features

-   **Role-Based Access Control (RBAC):** Restricts document retrieval
    according to user roles.
-   **Hybrid Search:** Combines semantic search and BM25 keyword search.
-   **Reciprocal Rank Fusion (RRF):** Combines results from multiple
    retrieval methods.
-   **Local Embeddings:** Uses Sentence Transformers for local embedding
    generation.
-   **Vector Database:** Uses ChromaDB for persistent vector storage.
-   **Document Processing:** Supports PDF, DOCX, TXT, and Markdown
    documents.
-   **Citation-Based Responses:** Provides supporting document
    references.
-   **Safe Refusal:** Avoids answering when relevant or authorized
    evidence is unavailable.
-   **Audit Tracing:** Stores query and retrieval details for debugging
    and evaluation.
-   **Automated Testing:** Includes unit tests for permissions,
    retrieval, and question-answering logic.

## Technology Stack

  Component              Technology
  ---------------------- ------------------------------
  Programming Language   Python
  Vector Database        ChromaDB
  Embedding Model        Sentence Transformers
  Embedding Model Name   all-MiniLM-L6-v2
  Keyword Retrieval      BM25
  Hybrid Ranking         Reciprocal Rank Fusion
  Document Parsing       PyMuPDF, python-docx, PyYAML
  Testing                Pytest
  Code Coverage          pytest-cov

## Project Architecture

The system follows a document ingestion and retrieval workflow.

### 1. Document Ingestion

-   Reads enterprise documents from department-specific folders.
-   Extracts content from supported file formats.
-   Parses YAML frontmatter for document metadata and access
    permissions.
-   Splits documents into heading-aware chunks.
-   Generates local embeddings.
-   Stores role-specific document records in ChromaDB.

### 2. Retrieval Pipeline

When a user submits a question:

1.  Validates the supplied user role.
2.  Applies role-based filtering.
3.  Performs semantic search using ChromaDB.
4.  Performs keyword search using BM25.
5.  Combines retrieval rankings using Reciprocal Rank Fusion.
6.  Selects relevant supporting evidence.

### 3. Answer Generation

The current implementation uses local extractive and heuristic evidence
selection to produce citation-based responses.

If sufficient supporting evidence is unavailable, the system returns a
safe refusal instead of generating an unsupported answer.

## Project Structure

``` text
enterprise-rag-assistant/
│
├── data/
│   ├── hr/
│   ├── finance/
│   ├── engineering/
│   └── legal/
│
├── evals/
│   ├── evaluation_dataset.json
│   └── run_evaluation.py
│
├── tests/
│   ├── conftest.py
│   ├── test_permissions.py
│   ├── test_qa_engine.py
│   └── test_rag_pipeline.py
│
├── notebooks/
├── traces/
├── chroma_db/
│
├── config.py
├── permissions.py
├── rag_pipeline.py
├── qa_engine.py
├── main.py
├── generate_dataset.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Role-Based Access Control

The system supports the following roles:

  Role              Access
  ----------------- ---------------------------------------------------
  Intern            No documents currently assigned
  Employee          General HR and permitted engineering information
  Engineer          Engineering documents
  Finance Manager   Finance documents
  HR Manager        HR documents, including restricted HR information
  Legal Counsel     Legal documents
  Executive         Authorized access across departments

Document permissions are defined through YAML frontmatter.

Example:

``` yaml
---
doc_id: hr_travel_policy
title: Employee Travel Policy
department: HR
sensitivity: internal
allowed_roles:
  - employee
  - hr_manager
  - executive
---
```

Access restrictions are applied during document ingestion and retrieval.

## Installation and Setup

### Prerequisites

-   Python 3.10 or later
-   Git
-   Visual Studio Code (recommended)

### Step 1: Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd enterprise-rag-assistant
```

### Step 2: Create a virtual environment

``` bash
python -m venv .venv
```

Activate it on Windows:

``` powershell
.venv\Scripts\activate
```

### Step 3: Install dependencies

``` bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Copy `.env.example` to `.env` and configure the required settings.

The current local-first retrieval and extractive answering workflow does
not require an active OpenAI API connection.

### Step 5: Generate the sample dataset

``` bash
python generate_dataset.py
```

### Step 6: Ingest enterprise documents

``` bash
python rag_pipeline.py
```

### Step 7: Run the application

``` bash
python main.py
```

## Evaluation

The project includes an evaluation dataset containing 25 test cases
across HR, Finance, Engineering, and Legal departments.

The evaluation covers:

-   Retrieval relevance
-   Mean Reciprocal Rank (MRR)
-   Recall@5
-   Answer keyword coverage
-   Grounded answer rate
-   Unauthorized access blocking

### Evaluation Results

  Metric                             Result
  -------------------------------- --------
  Evaluation Test Cases                  25
  Recall@5                             100%
  MRR                                 97.5%
  Answer Keyword Coverage              100%
  Grounded Answer Rate                 100%
  Unauthorized Access Block Rate       100%

These results represent performance on the project's defined evaluation
dataset, not a guarantee of production performance.

## Automated Testing

Run the complete test suite:

``` bash
python -m pytest -v
```

Run tests with code coverage:

``` bash
python -m pytest --cov=qa_engine --cov=permissions --cov=rag_pipeline --cov-report=term-missing
```

### Latest Test Results

  Module              Coverage
  ----------------- ----------
  permissions.py          100%
  qa_engine.py             93%
  rag_pipeline.py          94%
  **Overall**          **94%**

**Test status: 66 passed, 0 failed.**

## Current Implementation and Limitations

-   The current answer-generation component is extractive and
    heuristic-based; it does not currently perform live LLM-based
    response generation.
-   Embeddings and retrieval run locally.
-   The role is currently supplied by the caller. Production deployment
    should derive roles from an authenticated identity provider.
-   Grounding evaluation uses lightweight lexical checks and is not a
    full semantic entailment verification system.
-   Evaluation results are limited to the included test dataset.

## Future Enhancements

-   Integrate a local or hosted LLM for contextual answer generation.
-   Add authenticated user identity and enterprise SSO.
-   Introduce stronger semantic grounding and hallucination detection.
-   Add document versioning and incremental indexing.
-   Implement a web-based interface.
-   Improve observability and production monitoring.

## Project Objective

The goal of this project is to demonstrate how enterprise knowledge
retrieval can combine hybrid search, document-level permissions,
citation-based responses, and automated evaluation in a local-first RAG
architecture.
