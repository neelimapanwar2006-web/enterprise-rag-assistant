from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import numpy as np
import pytest

import rag_pipeline
from rag_pipeline import RAGPipeline


def make_pipeline():
    """Create pipeline without loading embedding model or ChromaDB."""
    return RAGPipeline.__new__(RAGPipeline)


# --------------------------------------------------
# 1. DOCUMENT METADATA PARSING
# --------------------------------------------------

def test_parse_document_with_valid_frontmatter():
    pipeline = make_pipeline()

    content = """---
doc_id: hr_test
title: HR Test Policy
department: HR
sensitivity: internal
allowed_roles:
  - employee
  - hr_manager
---

Employees receive annual leave.
"""

    result = pipeline.parse_document(
        Path("test.md"),
        content
    )

    assert result["doc_id"] == "hr_test"
    assert result["title"] == "HR Test Policy"
    assert result["department"] == "HR"
    assert result["sensitivity"] == "internal"
    assert result["allowed_roles"] == [
        "employee",
        "hr_manager"
    ]
    assert "Employees receive annual leave." in result["content"]


def test_parse_document_without_frontmatter():
    pipeline = make_pipeline()

    result = pipeline.parse_document(
        Path("sample.md"),
        "This is a plain document."
    )

    assert result["doc_id"] == "sample"
    assert result["title"] == "sample"
    assert result["department"] == "unknown"
    assert result["sensitivity"] == "restricted"
    assert result["allowed_roles"] == []


def test_parse_document_with_invalid_yaml():
    pipeline = make_pipeline()

    content = """---
doc_id: [invalid
allowed_roles:
  - employee
---

Document body.
"""

    result = pipeline.parse_document(
        Path("invalid.md"),
        content
    )

    assert result["doc_id"] == "invalid"
    assert result["allowed_roles"] == []
    assert "Document body." in result["content"]


def test_parse_document_rejects_invalid_role_values():
    pipeline = make_pipeline()

    content = """---
doc_id: test_doc
allowed_roles:
  - employee
  - ""
  - 123
  - null
  - hr_manager
---

Test content.
"""

    result = pipeline.parse_document(
        Path("roles.md"),
        content
    )

    assert result["allowed_roles"] == [
        "employee",
        "hr_manager"
    ]


def test_parse_document_removes_duplicate_roles():
    pipeline = make_pipeline()

    content = """---
allowed_roles:
  - employee
  - employee
  - hr_manager
---

Test content.
"""

    result = pipeline.parse_document(
        Path("duplicates.md"),
        content
    )

    assert result["allowed_roles"] == [
        "employee",
        "hr_manager"
    ]


# --------------------------------------------------
# 2. STRUCTURE-AWARE CHUNKING
# --------------------------------------------------

def test_chunk_document_with_headings():
    pipeline = make_pipeline()

    document = {
        "content": (
            "# Leave Policy\n"
            "Employees receive annual leave.\n"
            "## Eligibility\n"
            "All full-time employees are eligible."
        )
    }

    chunks = pipeline.chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0]["heading_path"] == "Leave Policy"
    assert chunks[1]["heading_path"] == (
        "Leave Policy > Eligibility"
    )


def test_chunk_document_without_headings():
    pipeline = make_pipeline()

    document = {
        "content": "This document has no headings."
    }

    chunks = pipeline.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["heading_path"] == "General"
    assert chunks[0]["text"] == (
        "This document has no headings."
    )


def test_chunk_document_with_empty_content():
    pipeline = make_pipeline()

    chunks = pipeline.chunk_document({
        "content": ""
    })

    assert chunks == []


def test_chunk_document_with_nested_headings():
    pipeline = make_pipeline()

    document = {
        "content": (
            "# Finance\n"
            "Finance overview.\n"
            "## Revenue\n"
            "Revenue details.\n"
            "### Quarterly Revenue\n"
            "Quarterly details.\n"
            "## Expenses\n"
            "Expense details."
        )
    }

    chunks = pipeline.chunk_document(document)

    assert len(chunks) == 4

    assert chunks[0]["heading_path"] == "Finance"

    assert chunks[1]["heading_path"] == (
        "Finance > Revenue"
    )

    assert chunks[2]["heading_path"] == (
        "Finance > Revenue > Quarterly Revenue"
    )

    assert chunks[3]["heading_path"] == (
        "Finance > Expenses"
    )


# --------------------------------------------------
# 3. DOCUMENT LOADING
# --------------------------------------------------

def test_load_text_document(tmp_path):
    pipeline = make_pipeline()

    file_path = tmp_path / "policy.txt"

    file_path.write_text(
        "Company travel policy.",
        encoding="utf-8"
    )

    result = pipeline.load_document(file_path)

    assert result["doc_id"] == "policy"
    assert result["content"] == "Company travel policy."


def test_load_markdown_document(tmp_path):
    pipeline = make_pipeline()

    file_path = tmp_path / "policy.md"

    file_path.write_text(
        "# Policy\nEmployees receive leave.",
        encoding="utf-8"
    )

    result = pipeline.load_document(file_path)

    assert result["doc_id"] == "policy"
    assert "Employees receive leave." in result["content"]


def test_load_unsupported_document():
    pipeline = make_pipeline()

    result = pipeline.load_document(
        Path("sample.xlsx")
    )

    assert result is None


# --------------------------------------------------
# 4. TOKENIZATION
# --------------------------------------------------

def test_tokenize_text():
    result = RAGPipeline.tokenize(
        "Enterprise RAG uses Hybrid Search!"
    )

    assert result == [
        "enterprise",
        "rag",
        "uses",
        "hybrid",
        "search"
    ]


# --------------------------------------------------
# 5. DOCUMENT INGESTION
# --------------------------------------------------

def test_ingest_document_without_access_roles():
    pipeline = make_pipeline()

    pipeline.load_document = Mock(
        return_value={
            "doc_id": "restricted_doc",
            "title": "Restricted Document",
            "department": "Legal",
            "sensitivity": "restricted",
            "allowed_roles": [],
            "content": "Confidential content."
        }
    )

    pipeline.collection = Mock()

    result = pipeline.ingest_document(
        Path("restricted.md")
    )

    assert result == 0
    pipeline.collection.upsert.assert_not_called()


def test_ingest_document_stores_role_specific_records():
    pipeline = make_pipeline()

    pipeline.load_document = Mock(
        return_value={
            "doc_id": "hr_test",
            "title": "HR Test",
            "department": "HR",
            "sensitivity": "internal",
            "allowed_roles": [
                "employee",
                "hr_manager"
            ],
            "content": "# Leave\nAnnual leave policy."
        }
    )

    pipeline.embedding_model = Mock()

    pipeline.embedding_model.encode.return_value = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ])

    pipeline.collection = Mock()

    result = pipeline.ingest_document(
        Path("hr_test.md")
    )

    assert result == 2

    pipeline.collection.upsert.assert_called_once()

    call_args = pipeline.collection.upsert.call_args.kwargs

    assert len(call_args["ids"]) == 2
    assert "employee" in call_args["ids"][0]
    assert "hr_manager" in call_args["ids"][1]


# --------------------------------------------------
# 6. SEMANTIC SEARCH
# --------------------------------------------------

def test_semantic_search_applies_role_filter():
    pipeline = make_pipeline()

    pipeline.embedding_model = Mock()
    pipeline.embedding_model.encode.return_value = np.array([
        [0.1, 0.2, 0.3]
    ])

    pipeline.collection = Mock()

    pipeline.collection.query.return_value = {
        "ids": [["doc1"]],
        "documents": [["Employee leave policy."]],
        "metadatas": [[
            {
                "doc_id": "hr_leave",
                "allowed_role": "employee"
            }
        ]],
        "distances": [[0.2]]
    }

    results = pipeline.semantic_search(
        "leave policy",
        "employee"
    )

    assert len(results) == 1
    assert results[0]["semantic_score"] == pytest.approx(0.8)

    call_args = pipeline.collection.query.call_args.kwargs

    assert call_args["where"] == {
        "allowed_role": "employee"
    }


def test_semantic_search_returns_empty_results():
    pipeline = make_pipeline()

    pipeline.embedding_model = Mock()
    pipeline.embedding_model.encode.return_value = np.array([
        [0.1, 0.2, 0.3]
    ])

    pipeline.collection = Mock()

    pipeline.collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

    results = pipeline.semantic_search(
        "unknown question",
        "employee"
    )

    assert results == []


# --------------------------------------------------
# 7. KEYWORD SEARCH
# --------------------------------------------------

def test_keyword_search_returns_relevant_document():
    pipeline = make_pipeline()

    pipeline.collection = Mock()

    pipeline.collection.get.return_value = {
        "ids": ["doc1", "doc2", "doc3"],
        "documents": [
            "Employees receive annual leave benefits.",
            "The engineering team uses Python.",
            "The database backup runs nightly."
        ],
        "metadatas": [
            {"doc_id": "hr_leave"},
            {"doc_id": "eng_python"},
            {"doc_id": "db_backup"}
        ]
    }

    results = pipeline.keyword_search(
        "annual leave benefits",
        "employee"
    )

    assert len(results) >= 1
    assert results[0]["metadata"]["doc_id"] == "hr_leave"


def test_keyword_search_returns_empty_for_no_documents():
    pipeline = make_pipeline()

    pipeline.collection = Mock()

    pipeline.collection.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": []
    }

    results = pipeline.keyword_search(
        "unknown query",
        "employee"
    )

    assert results == []


# --------------------------------------------------
# 8. HYBRID SEARCH AND RRF
# --------------------------------------------------

def test_hybrid_search_combines_semantic_and_keyword_results():
    pipeline = make_pipeline()

    semantic_results = [
        {
            "id": "doc1",
            "text": "Document one",
            "metadata": {"doc_id": "doc1"},
            "semantic_score": 0.9
        },
        {
            "id": "doc2",
            "text": "Document two",
            "metadata": {"doc_id": "doc2"},
            "semantic_score": 0.8
        }
    ]

    keyword_results = [
        {
            "id": "doc2",
            "text": "Document two",
            "metadata": {"doc_id": "doc2"},
            "keyword_score": 5.0
        },
        {
            "id": "doc3",
            "text": "Document three",
            "metadata": {"doc_id": "doc3"},
            "keyword_score": 4.0
        }
    ]

    pipeline.semantic_search = Mock(
        return_value=semantic_results
    )

    pipeline.keyword_search = Mock(
        return_value=keyword_results
    )

    results = pipeline.hybrid_search(
        "test question",
        "employee",
        top_k=3
    )

    assert len(results) == 3

    # doc2 appears in both result lists, so it receives
    # the highest combined reciprocal rank score.
    assert results[0]["id"] == "doc2"

    assert results[0]["rrf_score"] == pytest.approx(
        (1 / 62) + (1 / 61)
    )


def test_hybrid_search_respects_top_k():
    pipeline = make_pipeline()

    pipeline.semantic_search = Mock(
        return_value=[
            {
                "id": f"doc{i}",
                "text": f"Document {i}",
                "metadata": {"doc_id": f"doc{i}"},
                "semantic_score": 0.9
            }
            for i in range(5)
        ]
    )

    pipeline.keyword_search = Mock(
        return_value=[]
    )

    results = pipeline.hybrid_search(
        "test question",
        "employee",
        top_k=2
    )

    assert len(results) == 2


# --------------------------------------------------
# 1. COMPONENT INITIALIZATION
# --------------------------------------------------

def test_pipeline_initialization_sets_up_models_and_collection(tmp_path, monkeypatch):
    embedding_model = Mock()
    collection = Mock()
    client = Mock()
    client.get_or_create_collection.return_value = collection

    monkeypatch.setattr(
        rag_pipeline,
        "SentenceTransformer",
        Mock(return_value=embedding_model),
    )
    monkeypatch.setattr(
        rag_pipeline.chromadb,
        "PersistentClient",
        Mock(return_value=client),
    )
    monkeypatch.setattr(rag_pipeline, "CHROMA_DIR", tmp_path)
    monkeypatch.setattr(
        rag_pipeline,
        "EMBEDDING_MODEL",
        "test-embedding-model",
    )

    pipeline = RAGPipeline()

    assert pipeline.embedding_model is embedding_model
    assert pipeline.chroma_client is client
    assert pipeline.collection is collection
    assert pipeline.bm25_indexes == {}
    assert dict(pipeline.role_chunks) == {}

    client.get_or_create_collection.assert_called_once_with(
        name="company_documents",
        metadata={"hnsw:space": "cosine"},
    )


# --------------------------------------------------
# 2. PDF AND DOCX LOADING
# --------------------------------------------------

def test_load_pdf_document_extracts_text_and_parses_metadata(monkeypatch):
    pipeline = make_pipeline()

    page_one = Mock()
    page_one.get_text.return_value = "First PDF page."
    page_two = Mock()
    page_two.get_text.return_value = "Second PDF page."

    pdf_document = MagicMock()
    pdf_document.__enter__.return_value = [page_one, page_two]
    pdf_document.__exit__.return_value = False

    monkeypatch.setattr(
        rag_pipeline.fitz,
        "open",
        Mock(return_value=pdf_document),
    )

    result = pipeline.load_document(Path("travel.pdf"))

    assert result["doc_id"] == "travel"
    assert result["content"] == "First PDF page.\nSecond PDF page."


def test_load_docx_document_extracts_paragraphs_and_tables(monkeypatch):
    pipeline = make_pipeline()

    document = SimpleNamespace(
        paragraphs=[
            SimpleNamespace(text="  First paragraph.  "),
            SimpleNamespace(text=""),
            SimpleNamespace(text="Second paragraph."),
        ],
        tables=[
            SimpleNamespace(
                rows=[
                    SimpleNamespace(
                        cells=[
                            SimpleNamespace(text="Department"),
                            SimpleNamespace(text="Policy"),
                        ]
                    ),
                    SimpleNamespace(
                        cells=[
                            SimpleNamespace(text="HR"),
                            SimpleNamespace(text="Annual leave"),
                        ]
                    ),
                ]
            )
        ],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "Document",
        Mock(return_value=document),
    )

    result = pipeline.load_document(Path("hr_policy.docx"))

    assert result["doc_id"] == "hr_policy"
    assert result["content"] == (
        "First paragraph.  \n"
        "Second paragraph.\n"
        "Department | Policy\n"
        "HR | Annual leave"
    )


# --------------------------------------------------
# 3. METADATA AND CHUNKING EDGE CASES
# --------------------------------------------------

def test_parse_document_defaults_to_deny_all_when_allowed_roles_is_not_a_list():
    pipeline = make_pipeline()

    result = pipeline.parse_document(
        Path("policy.md"),
        """---
doc_id: policy
allowed_roles: employee
---
Policy content.
""",
    )

    assert result["allowed_roles"] == []
    assert result["content"] == "Policy content."


def test_chunk_document_uses_fallback_for_heading_without_body():
    pipeline = make_pipeline()

    content = "# Heading with no body"
    chunks = pipeline.chunk_document({"content": content})

    assert chunks == [{
        "text": content,
        "heading_path": "General",
    }]


# --------------------------------------------------
# 4. INGESTION EDGE CASES
# --------------------------------------------------

def test_ingest_document_returns_zero_for_unsupported_or_unreadable_file():
    pipeline = make_pipeline()
    pipeline.load_document = Mock(return_value=None)

    result = pipeline.ingest_document(Path("unsupported.xlsx"))

    assert result == 0


def test_ingest_document_returns_zero_when_allowed_document_has_no_chunks():
    pipeline = make_pipeline()
    pipeline.load_document = Mock(
        return_value={
            "doc_id": "empty_doc",
            "title": "Empty Document",
            "department": "HR",
            "sensitivity": "internal",
            "allowed_roles": ["employee"],
            "content": "",
        }
    )
    pipeline.embedding_model = Mock()
    pipeline.collection = Mock()

    result = pipeline.ingest_document(Path("empty.md"))

    assert result == 0
    pipeline.embedding_model.encode.assert_not_called()
    pipeline.collection.upsert.assert_not_called()


def test_ingest_directory_processes_only_supported_files(tmp_path, monkeypatch):
    pipeline = make_pipeline()

    (tmp_path / "policy.md").write_text("policy", encoding="utf-8")
    (tmp_path / "report.PDF").write_text("pdf", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")
    (tmp_path / "data.xlsx").write_text("ignored", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "guide.docx").write_text("docx", encoding="utf-8")

    monkeypatch.setattr(rag_pipeline, "DATA_DIR", tmp_path)

    processed = []

    def fake_ingest(file_path):
        processed.append(Path(file_path).name)
        return {
            "policy.md": 2,
            "report.PDF": 3,
            "notes.txt": 1,
            "guide.docx": 4,
        }[Path(file_path).name]

    pipeline.ingest_document = Mock(side_effect=fake_ingest)

    result = pipeline.ingest_directory()

    # The current implementation prints the total but does not return it.
    assert result is None
    assert set(processed) == {
        "policy.md",
        "report.PDF",
        "notes.txt",
        "guide.docx",
    }
    assert "data.xlsx" not in processed


# --------------------------------------------------
# 5. KEYWORD SEARCH EDGE CASES
# --------------------------------------------------

def test_keyword_search_returns_empty_when_all_bm25_scores_are_zero():
    pipeline = make_pipeline()
    pipeline.collection = Mock()
    pipeline.collection.get.return_value = {
        "ids": ["doc1", "doc2", "doc3"],
        "documents": [
            "Employees receive annual leave benefits.",
            "The engineering team uses Python.",
            "Database backups run every night.",
        ],
        "metadatas": [
            {"doc_id": "hr_leave"},
            {"doc_id": "eng_python"},
            {"doc_id": "db_backup"},
        ],
    }

    results = pipeline.keyword_search(
        "unmatchedtoken",
        "employee",
    )

    assert results == []


def test_keyword_search_respects_top_k():
    pipeline = make_pipeline()
    pipeline.collection = Mock()
    pipeline.collection.get.return_value = {
        "ids": ["doc1", "doc2", "doc3"],
        "documents": [
            "annual leave policy benefits",
            "annual leave entitlement details",
            "annual leave request procedure",
        ],
        "metadatas": [
            {"doc_id": "one"},
            {"doc_id": "two"},
            {"doc_id": "three"},
        ],
    }

    results = pipeline.keyword_search(
        "annual leave",
        "employee",
        top_k=1,
    )

    assert len(results) <= 1


# --------------------------------------------------
# 6. HYBRID SEARCH EDGE CASES
# --------------------------------------------------

def test_hybrid_search_returns_empty_when_both_retrievers_return_empty():
    pipeline = make_pipeline()
    pipeline.semantic_search = Mock(return_value=[])
    pipeline.keyword_search = Mock(return_value=[])

    results = pipeline.hybrid_search(
        "question with no matches",
        "employee",
    )

    assert results == []
