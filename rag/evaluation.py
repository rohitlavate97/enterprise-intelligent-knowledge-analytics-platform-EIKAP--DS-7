"""RAG evaluation harness — a fixed set of questions with known-correct grounded answers.

Runs whenever the retrieval pipeline or prompt changes, to catch regressions.
Same discipline as this prompt family's other RAG-containing platforms.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from shared.logging import get_logger
from rag.retrieval_engine import RetrievalEngine

logger = get_logger(__name__)


@dataclass
class EvaluationCase:
    """Represents a test case for RAG evaluation.

    Attributes:
        question: The query to evaluate.
        expected_answer: Expected keywords/phrases in the answer.
        expected_sources: Keywords that should appear in retrieved source paths.
        category: Test category (factual_retrieval, multi_source_synthesis, etc.).
    """
    question: str
    expected_answer: str
    expected_sources: List[str]
    category: str


class RAGEvaluationHarness:
    """Evaluation harness for testing the RAG retrieval pipeline.

    Provides a fixed set of evaluation cases and a regression check
    that reports any failures after pipeline changes.
    """

    def __init__(self, engine: RetrievalEngine) -> None:
        """Initializes the evaluation harness.

        Args:
            engine: The shared retrieval engine to evaluate.
        """
        self.engine = engine
        self.cases: List[EvaluationCase] = self._default_cases()

    def _default_cases(self) -> List[EvaluationCase]:
        """Returns built-in evaluation cases covering 5 categories.

        Returns:
            List of default evaluation test cases.
        """
        return [
            EvaluationCase(
                question="What is EIKAP?",
                expected_answer="Enterprise Intelligent Knowledge Analytics Platform",
                expected_sources=["eikap", "overview"],
                category="factual_retrieval",
            ),
            EvaluationCase(
                question="Compare the data pipeline and analytics modules.",
                expected_answer="data pipeline analytics",
                expected_sources=["pipeline", "analytics"],
                category="multi_source_synthesis",
            ),
            EvaluationCase(
                question="Find all mentions of machine learning.",
                expected_answer="machine learning",
                expected_sources=["machine_learning"],
                category="keyword_search",
            ),
            EvaluationCase(
                question="Summarize the security policy.",
                expected_answer="security authentication authorization",
                expected_sources=["security"],
                category="grounding_test",
            ),
            EvaluationCase(
                question="How do I bake a chocolate soufflé?",
                expected_answer="",
                expected_sources=[],
                category="negative_test",
            ),
        ]

    def add_case(self, case: EvaluationCase) -> None:
        """Adds a custom evaluation case.

        Args:
            case: The evaluation case to add.
        """
        self.cases.append(case)

    def evaluate(self, cases: Optional[List[EvaluationCase]] = None) -> Dict[str, Any]:
        """Runs evaluation on provided or default cases.

        For each case, checks:
        - answer_relevance: Does the answer contain expected keywords?
        - source_coverage: Do retrieved sources match expected source keywords?
        - grounding_score: Are citations present and non-empty?
        - confidence_score: Engine-reported confidence.

        Args:
            cases: Optional test cases (uses defaults if not provided).

        Returns:
            Evaluation report with per-case details and aggregate metrics.
        """
        eval_cases = cases if cases is not None else self.cases
        results: List[Dict[str, Any]] = []
        passed = 0
        total_confidence = 0.0
        total_grounding = 0.0

        for case in eval_cases:
            try:
                retrieval_result = self.engine.retrieve(query=case.question)

                retrieved_sources = retrieval_result.sources
                answer_lower = retrieval_result.answer.lower()

                # Check answer relevance — expected keywords appear in answer
                if case.expected_answer:
                    expected_keywords = case.expected_answer.lower().split()
                    answer_relevance = any(kw in answer_lower for kw in expected_keywords)
                else:
                    answer_relevance = True

                # Check source coverage — expected source keywords match retrieved sources
                if case.expected_sources:
                    sources_str = " ".join(s.lower() for s in retrieved_sources)
                    source_coverage = any(
                        exp.lower() in sources_str for exp in case.expected_sources
                    )
                else:
                    source_coverage = True

                # Negative test: low confidence means pass
                if case.category == "negative_test":
                    is_pass = retrieval_result.confidence < 0.5 or len(retrieval_result.citations) == 0
                else:
                    is_pass = answer_relevance and source_coverage

                if is_pass:
                    passed += 1

                total_confidence += retrieval_result.confidence

                # Grounding score: ratio of citations with non-empty snippets
                if retrieval_result.citations:
                    grounded_count = sum(
                        1 for c in retrieval_result.citations if c.content_snippet.strip()
                    )
                    grounding_score = grounded_count / len(retrieval_result.citations)
                else:
                    grounding_score = 0.0
                total_grounding += grounding_score

                results.append({
                    "question": case.question,
                    "category": case.category,
                    "passed": is_pass,
                    "confidence": retrieval_result.confidence,
                    "grounding_score": grounding_score,
                    "sources_retrieved": retrieved_sources,
                    "answer_relevance": answer_relevance,
                    "source_coverage": source_coverage,
                    "num_citations": len(retrieval_result.citations),
                })
            except Exception as e:
                logger.error("Error evaluating case", question=case.question, error=str(e))
                results.append({
                    "question": case.question,
                    "category": case.category,
                    "passed": False,
                    "error": str(e),
                })

        total = len(eval_cases)
        return {
            "total_cases": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total > 0 else 0.0,
            "avg_confidence": total_confidence / total if total > 0 else 0.0,
            "avg_grounding_score": total_grounding / total if total > 0 else 0.0,
            "results": results,
            "regression_detected": passed < total,
        }

    def run_regression_check(self) -> Dict[str, Any]:
        """Runs default cases and reports any regressions.

        Returns:
            Evaluation report from the default test cases.
        """
        logger.info("Running RAG regression check")
        return self.evaluate(self._default_cases())
