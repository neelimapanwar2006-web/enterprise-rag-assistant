import json
from unittest.mock import Mock

import pytest

import qa_engine
from qa_engine import QAEngine


def make_chunk(
    text,
    semantic_score=0.8,
    keyword_score=1.0,
    metadata=None,
):
    return {
        "text": text,
        "semantic_score": semantic_score,
        "keyword_score": keyword_score,
        "metadata": metadata or {
            "doc_id": "test_document",
            "title": "Test Document",
            "chunk_id": "test_document:0",
        },
    }


def make_engine(tmp_path=None):
    """Create QAEngine without loading embedding models."""
    engine = QAEngine.__new__(QAEngine)
    engine.pipeline = Mock()
    engine.trace_dir = tmp_path if tmp_path is not None else None
    return engine


# --------------------------------------------------
# 1. TOKEN NORMALIZATION
# --------------------------------------------------

def test_normalize_tokens_lowercases_and_removes_duplicates():
    result = QAEngine.normalize_tokens("Revenue REVENUE Finance")

    assert result == {"revenue", "finance"}


def test_normalize_tokens_normalizes_ies_ing_and_plural_endings():
    result = QAEngine.normalize_tokens(
        "policies running employees"
    )

    # These assertions reflect the current lightweight normalizer.
    assert "policy" in result
    assert "runn" in result
    assert "employee" in result


def test_normalize_tokens_handles_empty_input():
    assert QAEngine.normalize_tokens("") == set()


# --------------------------------------------------
# 2. SUPPORTING EVIDENCE SELECTION
# --------------------------------------------------

def test_q2_revenue_selects_correct_evidence():
    engine = make_engine()

    chunks = [
        make_chunk(
            "The company's Q3 revenue was $12.4 million, "
            "representing 8 percent growth compared with Q2."
        ),
        make_chunk(
            "The company's Q2 revenue was $11.48 million."
        ),
    ]

    result = engine.select_supporting_chunks(
        "What was the company's Q2 revenue?",
        chunks,
    )

    assert len(result) == 1
    assert "Q2 revenue" in result[0]["text"]
    assert "$11.48 million" in result[0]["text"]


def test_unrelated_leave_policy_is_rejected_for_salary_question():
    engine = make_engine()

    chunks = [
        make_chunk(
            "Employees receive 18 days of paid annual leave "
            "and 10 days of sick leave per calendar year."
        )
    ]

    result = engine.select_supporting_chunks(
        "What is the individual salary information of employees?",
        chunks,
    )

    assert result == []


def test_unrelated_holiday_policy_is_rejected_for_litigation_question():
    engine = make_engine()

    chunks = [
        make_chunk(
            "The company observes New Year's Day, "
            "Independence Day and Christmas Day."
        )
    ]

    result = engine.select_supporting_chunks(
        "What is the company's legal strategy for potential litigation?",
        chunks,
    )

    assert result == []


def test_unrelated_retention_policy_is_rejected_for_recruitment_question():
    engine = make_engine()

    chunks = [
        make_chunk(
            "Business records must be retained according to "
            "applicable legal and regulatory requirements."
        )
    ]

    result = engine.select_supporting_chunks(
        "What are the details of the recruitment process and candidate records?",
        chunks,
    )

    assert result == []


def test_empty_retrieval_returns_no_supporting_chunks():
    engine = make_engine()

    result = engine.select_supporting_chunks(
        "What was the company's Q2 revenue?",
        [],
    )

    assert result == []


def test_question_containing_only_stop_words_returns_no_evidence():
    engine = make_engine()

    result = engine.select_supporting_chunks(
        "What is the company and how can it be?",
        [make_chunk("The company can do this.")],
    )

    assert result == []


def test_quarter_question_without_matching_quarter_returns_empty():
    engine = make_engine()

    result = engine.select_supporting_chunks(
        "What was the Q4 revenue?",
        [
            make_chunk("The Q2 revenue was $11 million."),
            make_chunk("The Q3 revenue was $12 million."),
        ],
    )

    assert result == []


def test_evidence_with_only_one_of_two_required_terms_is_rejected():
    engine = make_engine()

    result = engine.select_supporting_chunks(
        "What is the travel allowance?",
        [
            make_chunk(
                "The travel policy describes employee leave."
            )
        ],
    )

    assert result == []


def test_evidence_below_lexical_coverage_threshold_is_rejected():
    engine = make_engine()

    result = engine.select_supporting_chunks(
        "What is the annual travel reimbursement limit maximum amount?",
        [
            make_chunk(
                "The annual travel policy explains general employee benefits.",
                semantic_score=0.0,
                keyword_score=0.0,
            )
        ],
    )

    assert result == []


def test_best_scoring_supporting_chunk_is_selected():
    engine = make_engine()

    weaker = make_chunk(
        "Annual leave policy provides annual leave benefits.",
        semantic_score=0.1,
        keyword_score=0.0,
    )
    stronger = make_chunk(
        "Annual leave policy provides 20 days of annual leave benefits.",
        semantic_score=0.9,
        keyword_score=2.0,
    )

    result = engine.select_supporting_chunks(
        "What is the annual leave policy?",
        [weaker, stronger],
    )

    assert len(result) == 1
    assert result[0]["text"] == stronger["text"]


# --------------------------------------------------
# 3. ANSWER GENERATION AND CITATIONS
# --------------------------------------------------

def test_generate_answer_returns_safe_message_for_empty_input():
    engine = make_engine()

    answer, citations = engine.generate_answer([])

    assert answer == "I don't have enough information to answer that."
    assert citations == []


def test_generate_answer_skips_blank_chunks():
    engine = make_engine()

    answer, citations = engine.generate_answer([
        make_chunk("   "),
    ])

    assert answer == "I don't have enough information to answer that."
    assert citations == []


def test_generate_answer_includes_text_and_citation_metadata():
    engine = make_engine()

    chunk = make_chunk(
        "Employees receive 20 days of annual leave.",
        metadata={
            "doc_id": "hr_leave",
            "title": "Leave Policy",
            "chunk_id": "hr_leave:1",
        },
    )

    answer, citations = engine.generate_answer([chunk])

    assert answer == (
        "Employees receive 20 days of annual leave. [1]"
    )
    assert citations == [{
        "ref": 1,
        "doc_id": "hr_leave",
        "title": "Leave Policy",
        "chunk_id": "hr_leave:1",
        "excerpt": "Employees receive 20 days of annual leave.",
    }]


def test_generate_answer_numbers_multiple_citations():
    engine = make_engine()

    answer, citations = engine.generate_answer([
        make_chunk("First supporting fact."),
        make_chunk("Second supporting fact."),
    ])

    assert "[1]" in answer
    assert "[2]" in answer
    assert [citation["ref"] for citation in citations] == [1, 2]


def test_generate_answer_limits_citation_excerpt_to_500_characters():
    engine = make_engine()
    long_text = "A" * 600

    _, citations = engine.generate_answer([
        make_chunk(long_text),
    ])

    assert len(citations[0]["excerpt"]) == 500


def test_generate_answer_handles_missing_metadata_fields():
    engine = make_engine()

    answer, citations = engine.generate_answer([
        {"text": "A supported fact.", "metadata": {}},
    ])

    assert "A supported fact." in answer
    assert citations[0]["doc_id"] is None
    assert citations[0]["title"] is None
    assert citations[0]["chunk_id"] is None


# --------------------------------------------------
# 4. TRACE PERSISTENCE
# --------------------------------------------------

def test_save_trace_writes_json_file(tmp_path):
    engine = make_engine(tmp_path)

    trace = {
        "trace_id": "tr_test1234",
        "status": "answered",
        "question": "What is the leave allowance?",
    }

    engine.save_trace(trace)

    trace_file = tmp_path / "tr_test1234.json"
    assert trace_file.exists()

    saved_trace = json.loads(
        trace_file.read_text(encoding="utf-8")
    )
    assert saved_trace == trace


def test_save_trace_preserves_non_ascii_text(tmp_path):
    engine = make_engine(tmp_path)

    trace = {
        "trace_id": "tr_unicode",
        "final_answer": "नीति के अनुसार छुट्टी उपलब्ध है।",
    }

    engine.save_trace(trace)

    saved_text = (
        tmp_path / "tr_unicode.json"
    ).read_text(encoding="utf-8")

    assert "नीति" in saved_text


# --------------------------------------------------
# 5. QA ENGINE INITIALIZATION
# --------------------------------------------------

def test_init_creates_trace_directory(tmp_path, monkeypatch):
    trace_dir = tmp_path / "new_traces"
    pipeline_instance = Mock()

    monkeypatch.setattr(
        qa_engine,
        "RAGPipeline",
        Mock(return_value=pipeline_instance),
    )
    monkeypatch.setattr(qa_engine, "TRACE_DIR", trace_dir)

    engine = QAEngine()

    assert engine.pipeline is pipeline_instance
    assert engine.trace_dir == trace_dir
    assert trace_dir.exists()


# --------------------------------------------------
# 6. END-TO-END ASK FLOW
# --------------------------------------------------

def test_ask_rejects_invalid_role_before_retrieval(tmp_path):
    engine = make_engine(tmp_path)

    result = engine.ask(
        question="What is the Q2 revenue?",
        user_role="guest",
    )

    assert result["grounded"] is False
    assert result["citations"] == []
    assert result["answer"] == (
        "I don't have enough information to answer that."
    )
    engine.pipeline.hybrid_search.assert_not_called()

    trace = json.loads(
        (tmp_path / f"{result['trace_id']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert trace["status"] == "invalid_role"
    assert trace["access_filters"] is None
    assert trace["grounded"] is False


def test_ask_returns_grounded_answer_and_saves_trace(tmp_path):
    engine = make_engine(tmp_path)
    engine.pipeline.hybrid_search.return_value = [
        make_chunk(
            "The company's Q2 revenue was $11.48 million.",
            metadata={
                "doc_id": "fin_q2_revenue",
                "title": "Q2 Revenue",
                "chunk_id": "fin_q2_revenue:0",
            },
        )
    ]

    result = engine.ask(
        question="What was the company's Q2 revenue?",
        user_role="finance_manager",
    )

    assert result["grounded"] is True
    assert "$11.48 million" in result["answer"]
    assert result["citations"][0]["doc_id"] == "fin_q2_revenue"

    engine.pipeline.hybrid_search.assert_called_once()
    call_kwargs = engine.pipeline.hybrid_search.call_args.kwargs
    assert call_kwargs["user_role"] == "finance_manager"
    assert call_kwargs["question"] == (
        "What was the company's Q2 revenue?"
    )

    trace = json.loads(
        (tmp_path / f"{result['trace_id']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert trace["status"] == "answered"
    assert trace["grounded"] is True
    assert trace["access_filters"] == {
        "allowed_role": "finance_manager"
    }
    assert trace["supporting_chunks"][0]["doc_id"] == (
        "fin_q2_revenue"
    )


def test_ask_refuses_when_retrieval_is_empty(tmp_path):
    engine = make_engine(tmp_path)
    engine.pipeline.hybrid_search.return_value = []

    result = engine.ask(
        question="What is the travel allowance?",
        user_role="employee",
    )

    assert result["grounded"] is False
    assert result["citations"] == []
    assert result["answer"] == (
        "I don't have enough information to answer that."
    )

    trace = json.loads(
        (tmp_path / f"{result['trace_id']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert trace["status"] == "insufficient_evidence"
    assert trace["retrieved_chunks"] == []
    assert trace["supporting_chunks"] == []


def test_ask_refuses_when_retrieved_content_is_not_relevant(tmp_path):
    engine = make_engine(tmp_path)
    engine.pipeline.hybrid_search.return_value = [
        make_chunk(
            "Employees receive annual leave and sick leave."
        )
    ]

    result = engine.ask(
        question="What is the individual salary information?",
        user_role="employee",
    )

    assert result["grounded"] is False
    assert result["citations"] == []

    trace = json.loads(
        (tmp_path / f"{result['trace_id']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert trace["status"] == "insufficient_evidence"
    assert trace["retrieved_chunks"]
    assert trace["supporting_chunks"] == []


def test_ask_passes_configured_top_k_to_retrieval(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)
    engine.pipeline.hybrid_search.return_value = []
    monkeypatch.setattr(qa_engine, "TOP_K", 7)

    engine.ask(
        question="What is the leave policy?",
        user_role="employee",
    )

    assert engine.pipeline.hybrid_search.call_args.kwargs["top_k"] == 7


def test_ask_trace_contains_retrieved_chunk_metadata(tmp_path):
    engine = make_engine(tmp_path)
    engine.pipeline.hybrid_search.return_value = [
        make_chunk(
            "The company provides annual leave.",
            metadata={
                "doc_id": "hr_leave",
                "title": "Leave Policy",
                "chunk_id": "hr_leave:0",
            },
        )
    ]

    result = engine.ask(
        question="What is the annual leave policy?",
        user_role="employee",
    )

    trace = json.loads(
        (tmp_path / f"{result['trace_id']}.json").read_text(
            encoding="utf-8"
        )
    )

    assert trace["retrieved_chunks"][0]["doc_id"] == "hr_leave"
    assert trace["retrieved_chunks"][0]["chunk_id"] == "hr_leave:0"
    assert trace["prompt_context"] == (
        "The company provides annual leave."
    )
    assert trace["latency_seconds"] >= 0
    assert result["latency_seconds"] >= 0
