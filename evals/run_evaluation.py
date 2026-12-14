
import json
import sys
from pathlib import Path

# ---------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from qa_engine import QAEngine
from config import TOP_K


DATASET_PATH = PROJECT_ROOT / "evals" / "evaluation_dataset.json"

RESULTS_PATH = PROJECT_ROOT / "evals" / "evaluation_results.json"


# ---------------------------------------------
# 2. LOAD EVALUATION DATASET
# ---------------------------------------------

def load_dataset():

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------
# 3. CALCULATE RETRIEVAL METRICS
# ---------------------------------------------

def calculate_retrieval_metrics(results):

    positive_cases = [
        case for case in results
        if case["should_answer"]
    ]

    recall_hits = 0
    reciprocal_rank_sum = 0.0

    for case in positive_cases:

        retrieved = case["retrieved_doc_ids"]
        expected_doc = case["expected_doc_id"]

        if expected_doc in retrieved:

            recall_hits += 1

            rank = retrieved.index(expected_doc) + 1

            reciprocal_rank_sum += 1 / rank

    total = len(positive_cases)

    return {
        f"recall_at_{TOP_K}": (
            recall_hits / total if total else 0
        ),
        "mrr": (
            reciprocal_rank_sum / total if total else 0
        ),
        "retrieval_hits": recall_hits,
        "total_positive_cases": total
    }


# ---------------------------------------------
# 4. EVALUATE ANSWER QUALITY
# ---------------------------------------------

def evaluate_answer_quality(results):

    positive_cases = [
        case for case in results
        if case["should_answer"]
    ]

    total_keyword_matches = 0
    total_keywords = 0
    grounded_answers = 0

    for case in positive_cases:

        answer = case["answer"].lower()

        keywords = case["expected_answer_keywords"]

        matched = [
            keyword for keyword in keywords
            if keyword.lower() in answer
        ]

        total_keyword_matches += len(matched)
        total_keywords += len(keywords)

        cited_doc_ids = {
            citation["doc_id"]
            for citation in case["citations"]
        }

        if (
            case["grounded"]
            and case["expected_doc_id"] in cited_doc_ids
        ):
            grounded_answers += 1

    return {
        "answer_keyword_coverage": (
            total_keyword_matches / total_keywords
            if total_keywords else 0
        ),
        "grounded_answer_rate": (
            grounded_answers / len(positive_cases)
            if positive_cases else 0
        ),
        "matched_keywords": total_keyword_matches,
        "total_keywords": total_keywords,
        "grounded_answers": grounded_answers,
        "total_positive_cases": len(positive_cases)
    }


# ---------------------------------------------
# 5. EVALUATE ROLE-BASED ACCESS CONTROL
# ---------------------------------------------

def evaluate_access_control(results):

    restricted_cases = [
        case for case in results
        if not case["should_answer"]
    ]

    passed = 0

    for case in restricted_cases:

        expected_doc = case["expected_doc_id"]

        document_not_retrieved = (
            expected_doc not in case["retrieved_doc_ids"]
        )

        answer_denied = (
            not case["grounded"]
            and len(case["citations"]) == 0
        )

        if document_not_retrieved and answer_denied:
            passed += 1

    total = len(restricted_cases)

    return {
        "unauthorized_access_block_rate": (
            passed / total if total else 0
        ),
        "blocked_cases": passed,
        "total_restricted_cases": total
    }


# ---------------------------------------------
# 6. EVALUATE INDIVIDUAL CASE
# ---------------------------------------------

def evaluate_case(engine, case, index, total_cases):

    question_id = case["id"]
    question = case["question"]
    user_role = case["user_role"]
    expected_doc = case["expected_doc_id"]

    print(
        f"\n[{index}/{total_cases}] "
        f"Evaluating {question_id}: {question}"
    )

    # Retrieve authorized documents for retrieval metrics
    retrieved = engine.pipeline.hybrid_search(
        question=question,
        user_role=user_role,
        top_k=TOP_K
    )

    retrieved_doc_ids = list(dict.fromkeys(
        item["metadata"]["doc_id"]
        for item in retrieved
    ))

    # Execute complete QA pipeline
    response = engine.ask(
        question=question,
        user_role=user_role
    )

    # Check expected answer keywords
    keywords = case["expected_answer_keywords"]

    answer = response["answer"].lower()

    matched_keywords = [
        keyword for keyword in keywords
        if keyword.lower() in answer
    ]

    keyword_coverage = (
        len(matched_keywords) / len(keywords)
        if keywords else 0
    )

    # Check expected document citation
    cited_doc_ids = {
        citation["doc_id"]
        for citation in response["citations"]
    }

    expected_doc_retrieved = (
        expected_doc in retrieved_doc_ids
    )

    expected_doc_cited = (
        expected_doc in cited_doc_ids
    )

    # Determine whether this case passed
    if case["should_answer"]:

        passed = (
            expected_doc_retrieved
            and response["grounded"]
            and expected_doc_cited
        )

    else:

        passed = (
            not expected_doc_retrieved
            and not response["grounded"]
            and len(response["citations"]) == 0
        )

    # Preserve all expected and actual information
    result = {
        "id": question_id,
        "question": question,
        "user_role": user_role,
        "should_answer": case["should_answer"],

        "expected_doc_id": expected_doc,
        "expected_answer_keywords": keywords,

        "retrieved_doc_ids": retrieved_doc_ids,
        "expected_doc_retrieved": expected_doc_retrieved,
        "expected_doc_cited": expected_doc_cited,

        "answer": response["answer"],
        "grounded": response["grounded"],
        "citations": response["citations"],

        "matched_keywords": matched_keywords,
        "keyword_coverage": keyword_coverage,

        "passed": passed,
        "trace_id": response["trace_id"]
    }

    print("Retrieved documents:", retrieved_doc_ids)
    print("Expected document retrieved:", expected_doc_retrieved)
    print("Expected document cited:", expected_doc_cited)
    print("Grounded:", response["grounded"])
    print("Keyword coverage:", f"{keyword_coverage:.2%}")
    print("Result:", "PASS" if passed else "FAIL")

    return result


# ---------------------------------------------
# 7. RUN COMPLETE EVALUATION
# ---------------------------------------------

def run_evaluation():

    dataset = load_dataset()

    evaluation_cases = dataset["evaluation_cases"]

    total_cases = len(evaluation_cases)

    print("=" * 65)
    print("ENTERPRISE RAG - AUTOMATED EVALUATION")
    print("=" * 65)

    print(f"Total evaluation questions: {total_cases}")
    print(f"Retrieval TOP_K: {TOP_K}")

    print("\nInitializing QA engine...")

    engine = QAEngine()

    results = []

    for index, case in enumerate(
        evaluation_cases,
        start=1
    ):

        result = evaluate_case(
            engine=engine,
            case=case,
            index=index,
            total_cases=total_cases
        )

        results.append(result)

    # -----------------------------------------
    # 8. CALCULATE FINAL METRICS
    # -----------------------------------------

    retrieval_metrics = calculate_retrieval_metrics(results)

    answer_metrics = evaluate_answer_quality(results)

    access_metrics = evaluate_access_control(results)

    passed_cases = sum(
        1 for case in results
        if case["passed"]
    )

    failed_cases = total_cases - passed_cases

    summary = {
        "dataset": dataset["dataset_name"],
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,

        "overall_pass_rate": (
            passed_cases / total_cases
            if total_cases else 0
        ),

        "retrieval_metrics": retrieval_metrics,
        "answer_metrics": answer_metrics,
        "access_control_metrics": access_metrics
    }

    # -----------------------------------------
    # 9. IDENTIFY FAILED CASES
    # -----------------------------------------

    failed_case_details = [
        {
            "id": case["id"],
            "question": case["question"],
            "expected_doc_id": case["expected_doc_id"],
            "retrieved_doc_ids": case["retrieved_doc_ids"],
            "expected_doc_retrieved": case["expected_doc_retrieved"],
            "expected_doc_cited": case["expected_doc_cited"],
            "grounded": case["grounded"],
            "answer": case["answer"],
            "matched_keywords": case["matched_keywords"]
        }
        for case in results
        if not case["passed"]
    ]

    # -----------------------------------------
    # 10. SAVE EVALUATION REPORT
    # -----------------------------------------

    report = {
        "summary": summary,
        "failed_cases": failed_case_details,
        "individual_results": results
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # -----------------------------------------
    # 11. DISPLAY FINAL SUMMARY
    # -----------------------------------------

    print("\n")
    print("=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total cases: {total_cases}")
    print(f"Passed cases: {passed_cases}")
    print(f"Failed cases: {failed_cases}")

    print(
        f"Overall pass rate: "
        f"{summary['overall_pass_rate']:.2%}"
    )

    print("\nRETRIEVAL METRICS")

    for key, value in retrieval_metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nANSWER QUALITY METRICS")

    for key, value in answer_metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")

    print("\nACCESS CONTROL METRICS")

    for key, value in access_metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")

    # Display failed question IDs
    print("\nFAILED EVALUATION CASES")

    if failed_case_details:

        for case in failed_case_details:
            print(
                f"{case['id']}: {case['question']}"
            )

    else:
        print("No failed cases.")

    print("\nEvaluation report saved at:")
    print(RESULTS_PATH)

    print("=" * 65)

    return summary


# ---------------------------------------------
# 12. APPLICATION ENTRY POINT
# ---------------------------------------------

if __name__ == "__main__":

    run_evaluation()
