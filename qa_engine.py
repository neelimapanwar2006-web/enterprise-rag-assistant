
import json
import re
import time
import uuid
from datetime import datetime, timezone

from rag_pipeline import RAGPipeline
from permissions import validate_role
from config import TRACE_DIR, TOP_K


class QAEngine:
    def __init__(self):
        self.pipeline = RAGPipeline()
        self.trace_dir = TRACE_DIR
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def normalize_tokens(text):
        tokens = re.findall(
            r"\b[a-zA-Z0-9$%]+\b",
            text.lower()
        )

        normalized = []

        for word in tokens:
            if len(word) > 4 and word.endswith("ies"):
                word = word[:-3] + "y"
            elif len(word) > 5 and word.endswith("ing"):
                word = word[:-3]
            elif len(word) > 4 and word.endswith("s"):
                word = word[:-1]

            normalized.append(word)

        return set(normalized)

    def select_supporting_chunks(self, question, retrieved):
        if not retrieved:
            return []

        stop_words = {
            "what", "when", "where", "which", "who",
            "how", "why", "was", "were", "is", "are",
            "the", "a", "an", "of", "for", "to",
            "in", "on", "at", "by", "with", "do",
            "does", "did", "can", "could", "would",
            "should", "company", "companys", "and",
            "or", "their", "this", "that", "it",
            "must", "may", "be", "before", "after"
        }

        question_tokens = self.normalize_tokens(question)
        question_tokens = question_tokens - stop_words

        if not question_tokens:
            return []

        # Quarter-specific revenue validation.
        quarter_match = re.search(
            r"\b(Q[1-4])\s+revenue\b",
            question,
            re.IGNORECASE
        )

        candidates = retrieved

        if quarter_match:
            target_quarter = quarter_match.group(1)

            target_pattern = re.compile(
                rf"\b{re.escape(target_quarter)}\s+revenue\b",
                re.IGNORECASE
            )

            # Only documents explicitly mentioning the requested
            # quarter's revenue can support this answer.
            candidates = [
                item for item in retrieved
                if target_pattern.search(item.get("text", ""))
            ]

            if not candidates:
                return []

        scored_chunks = []

        for item in candidates:
            text = item.get("text", "")
            chunk_tokens = self.normalize_tokens(text)

            matched_tokens = question_tokens & chunk_tokens
            matched_count = len(matched_tokens)

            # Require actual lexical evidence.
            # Semantic similarity alone is not sufficient.
            minimum_matches = min(2, len(question_tokens))

            if matched_count < minimum_matches:
                continue

            lexical_coverage = (
                matched_count / len(question_tokens)
            )

            # At least half of the meaningful question terms
            # must be supported by the retrieved chunk.
            if lexical_coverage < 0.5:
                continue

            semantic_score = item.get("semantic_score", 0)
            keyword_score = item.get("keyword_score", 0)

            score = (
                lexical_coverage
                + semantic_score * 0.25
                + keyword_score * 0.05
            )

            # Additional confidence for exact quarter-revenue evidence.
            if quarter_match:
                score += 0.5

            scored_chunks.append((score, item))

        if not scored_chunks:
            return []

        scored_chunks.sort(
            key=lambda x: x[0],
            reverse=True
        )

        best_score, best_chunk = scored_chunks[0]

        if best_score < 0.45:
            return []

        return [best_chunk]

    def generate_answer(self, retrieved):
        if not retrieved:
            return (
                "I don't have enough information to answer that.",
                []
            )

        answer_parts = []
        citations = []

        for index, item in enumerate(retrieved, start=1):
            text = item.get("text", "").strip()

            if not text:
                continue

            answer_parts.append(f"{text} [{index}]")

            metadata = item.get("metadata", {})

            citations.append({
                "ref": index,
                "doc_id": metadata.get("doc_id"),
                "title": metadata.get("title"),
                "chunk_id": metadata.get("chunk_id"),
                "excerpt": text[:500]
            })

        if not answer_parts:
            return (
                "I don't have enough information to answer that.",
                []
            )

        return "\n".join(answer_parts), citations

    def save_trace(self, trace):
        trace_id = trace["trace_id"]
        trace_path = self.trace_dir / f"{trace_id}.json"

        with open(
            trace_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                trace,
                file,
                indent=4,
                ensure_ascii=False
            )

    def ask(self, question, user_role):
        trace_id = f"tr_{uuid.uuid4().hex[:8]}"
        start_time = time.time()

        answer = "I don't have enough information to answer that."
        citations = []
        retrieved = []
        supporting_chunks = []
        grounded = False

        # Validate role before performing retrieval.
        if not validate_role(user_role):
            latency = time.time() - start_time

            trace = {
                "trace_id": trace_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "question": question,
                "user_role": user_role,
                "status": "invalid_role",
                "access_filters": None,
                "retrieved_chunks": [],
                "supporting_chunks": [],
                "prompt_context": "",
                "final_answer": answer,
                "citations": [],
                "grounded": False,
                "latency_seconds": latency
            }

            self.save_trace(trace)

            return {
                "answer": answer,
                "citations": [],
                "grounded": False,
                "trace_id": trace_id,
                "latency_seconds": latency
            }

        # Role-filtered hybrid retrieval.
        retrieved = self.pipeline.hybrid_search(
            question=question,
            user_role=user_role,
            top_k=TOP_K
        )

        # Select only chunks with sufficient question-term evidence.
        supporting_chunks = self.select_supporting_chunks(
            question,
            retrieved
        )

        if supporting_chunks:
            answer, citations = self.generate_answer(
                supporting_chunks
            )

            grounded = bool(citations)

        latency = time.time() - start_time

        trace = {
            "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "user_role": user_role,
            "status": (
                "answered"
                if grounded
                else "insufficient_evidence"
            ),
            "access_filters": {
                "allowed_role": user_role
            },
            "retrieved_chunks": [
                {
                    "doc_id": item.get(
                        "metadata", {}
                    ).get("doc_id"),
                    "chunk_id": item.get(
                        "metadata", {}
                    ).get("chunk_id"),
                    "score": item.get("score")
                }
                for item in retrieved
            ],
            "supporting_chunks": [
                {
                    "doc_id": item.get(
                        "metadata", {}
                    ).get("doc_id"),
                    "chunk_id": item.get(
                        "metadata", {}
                    ).get("chunk_id")
                }
                for item in supporting_chunks
            ],
            "prompt_context": "\n\n".join(
                item.get("text", "")
                for item in supporting_chunks
            ),
            "final_answer": answer,
            "citations": citations,
            "grounded": grounded,
            "latency_seconds": latency
        }

        self.save_trace(trace)

        return {
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
            "latency_seconds": latency
        }


if __name__ == "__main__":
    engine = QAEngine()

    result = engine.ask(
        question="What was the company's Q2 revenue?",
        user_role="finance_manager"
    )

    print("\nAnswer:")
    print(result["answer"])

    print("\nCitations:")
    print(json.dumps(result["citations"], indent=4))

    print("\nGrounded:", result["grounded"])
