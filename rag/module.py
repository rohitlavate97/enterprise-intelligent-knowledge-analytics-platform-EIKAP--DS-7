"""RAG Platform module implementing the EIKAPModule interface.

Provides retrieval-augmented generation with three use-case frontends
sharing one retrieval engine:
1. Enterprise Knowledge Assistant (Q&A)
2. Intelligent Document Search (passage ranking)
3. Multi-document Question Answering (cross-document synthesis)

Standard maturity — grounding is enforced via mandatory citation support.
"""
import time
from typing import Any, Dict, List, Type

from pydantic import BaseModel

from module_registry.base import EIKAPModule, ModuleMetadata, ModuleCategory, MaturityLabel
from rag.schemas import RAGInput, RAGOutput, RAGCitation
from rag.retrieval_engine import RetrievalEngine
from rag.use_cases import KnowledgeAssistant, DocumentSearcher, MultiDocQA
from rag.evaluation import RAGEvaluationHarness
from shared.logging import get_logger

logger = get_logger(__name__)


class RAGModule(EIKAPModule):
    """EIKAP RAG Platform module.

    Integrates the retrieval engine, three use-case frontends,
    and the evaluation harness into a single EIKAPModule-compliant
    module with Standard maturity.
    """

    def __init__(
        self,
        embedder_type: str = "dense",
        chunking_strategy: str = "recursive",
        chunk_size: int = 512,
        embedding_dimension: int = 256,
        top_k: int = 5,
    ) -> None:
        """Initializes the RAG module.

        Args:
            embedder_type: Embedding backend ('dense' or 'tfidf').
            chunking_strategy: Chunking strategy ('fixed', 'sentence', 'recursive').
            chunk_size: Maximum chunk size in characters.
            embedding_dimension: Dimension of embedding vectors.
            top_k: Default number of results to retrieve.
        """
        self.engine = RetrievalEngine(
            embedder_type=embedder_type,
            chunking_strategy=chunking_strategy,
            chunk_size=chunk_size,
            embedding_dimension=embedding_dimension,
            top_k=top_k,
        )
        self.knowledge_assistant = KnowledgeAssistant(self.engine)
        self.document_searcher = DocumentSearcher(self.engine)
        self.multi_doc_qa = MultiDocQA(self.engine)
        self.evaluation_harness = RAGEvaluationHarness(self.engine)
        logger.info("Initialized RAGModule")

    @property
    def metadata(self) -> ModuleMetadata:
        """Returns module metadata."""
        return ModuleMetadata(
            name="rag_platform",
            version="0.1.0",
            description=(
                "Retrieval-Augmented Generation Platform with Enterprise Knowledge Assistant, "
                "Intelligent Document Search, and Multi-document Question Answering"
            ),
            category=ModuleCategory.RAG,
            maturity=MaturityLabel.STANDARD,
            author="EIKAP Team",
            dependencies=["faiss-cpu", "scikit-learn", "numpy"],
            tags=["rag", "retrieval", "knowledge-base", "document-search", "qa"],
            latency_target_ms=500.0,
        )

    @property
    def input_schema(self) -> Type[BaseModel]:
        """Returns the input schema class."""
        return RAGInput

    @property
    def output_schema(self) -> Type[BaseModel]:
        """Returns the output schema class."""
        return RAGOutput

    def train(self, data: Any, **kwargs: Any) -> Dict[str, Any]:
        """Ingests documents into the retrieval engine (RAG 'training').

        Args:
            data: Can be a list of file paths (List[str]), a list of raw texts,
                  or a dict with 'file_paths' and/or 'raw_texts' keys.
            **kwargs: Additional arguments (doc_types for file ingestion).

        Returns:
            Training result with number of chunks ingested.
        """
        total_chunks = 0

        if isinstance(data, dict):
            file_paths = data.get("file_paths", [])
            raw_texts = data.get("raw_texts", [])
            doc_types = data.get("doc_types")
        elif isinstance(data, list):
            if data and isinstance(data[0], str) and len(data[0]) > 260:
                raw_texts = data
                file_paths = []
            else:
                file_paths = data
                raw_texts = []
            doc_types = kwargs.get("doc_types")
        else:
            return {"status": "no_data", "chunks_ingested": 0}

        if file_paths:
            total_chunks += self.engine.ingest_batch(
                file_paths, doc_types=doc_types
            )

        for text in raw_texts:
            total_chunks += self.engine.ingest_text(text)

        return {"status": "trained", "chunks_ingested": total_chunks}

    def predict(self, input_data: Any, **kwargs: Any) -> Any:
        """Routes prediction to the appropriate use-case frontend.

        Args:
            input_data: RAGInput dict or instance with task, query, etc.
            **kwargs: Additional arguments.

        Returns:
            RAGOutput with answer, citations, sources, and confidence.
        """
        start_time = time.time()
        validated = self.validate_input(input_data)

        # Ingest any provided documents or raw texts
        if validated.document_paths:
            self.engine.ingest_batch(validated.document_paths)
        for text in validated.raw_texts:
            self.engine.ingest_text(text)

        # Route to the appropriate use-case frontend
        if validated.task == "knowledge_assistant":
            result = self.knowledge_assistant.query(
                validated.query,
                top_k=validated.top_k,
                metadata_filter=validated.metadata_filter,
            )
        elif validated.task == "document_search":
            result = self.document_searcher.search(
                validated.query,
                top_k=validated.top_k,
                metadata_filter=validated.metadata_filter,
            )
        elif validated.task == "multi_doc_qa":
            result = self.multi_doc_qa.answer(
                validated.query,
                top_k=validated.top_k,
            )
        else:
            result = self.knowledge_assistant.query(
                validated.query,
                top_k=validated.top_k,
            )

        exec_time = (time.time() - start_time) * 1000

        # Build citations for output
        raw_citations = result.get("citations", [])
        output_citations: List[RAGCitation] = []
        for c in raw_citations:
            if isinstance(c, dict):
                output_citations.append(RAGCitation(
                    source=str(c.get("source", "")),
                    chunk_id=str(c.get("chunk_id", "")),
                    content_snippet=str(c.get("content_snippet", "")),
                    relevance_score=float(c.get("relevance_score", 0.0)),
                    page_number=c.get("page_number"),
                ))

        return RAGOutput(
            task=validated.task,
            answer=result.get("answer", ""),
            citations=output_citations,
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0),
            num_chunks_retrieved=len(output_citations),
            execution_time_ms=exec_time,
        )

    def explain(self, input_data: Any, prediction: Any, **kwargs: Any) -> Dict[str, Any]:
        """Provides explanation for RAG predictions.

        For RAG modules, explainability is primarily via citations —
        every claim is traced to its source chunk.

        Args:
            input_data: The original input.
            prediction: The prediction output.
            **kwargs: Additional arguments.

        Returns:
            Explanation with citations and retrieval details.
        """
        if isinstance(prediction, RAGOutput):
            return {
                "method": "citation_tracing",
                "citations": [c.model_dump() for c in prediction.citations],
                "sources": prediction.sources,
                "confidence": prediction.confidence,
                "num_chunks": prediction.num_chunks_retrieved,
                "grounding_mechanism": "Every claim is traced to a specific retrieved chunk via citation markers",
            }
        return {
            "method": "citation_tracing",
            "citations": [],
            "sources": [],
            "grounding_mechanism": "Citation-based grounding",
        }

    def evaluate(self, test_data: Any, **kwargs: Any) -> Dict[str, float]:
        """Evaluates the RAG module using the evaluation harness.

        Args:
            test_data: Optional evaluation cases (uses defaults if None).
            **kwargs: Additional arguments.

        Returns:
            Evaluation metrics including pass_rate and grounding_score.
        """
        report = self.evaluation_harness.evaluate()
        return {
            "pass_rate": report["pass_rate"],
            "avg_confidence": report["avg_confidence"],
            "avg_grounding_score": report["avg_grounding_score"],
            "total_cases": float(report["total_cases"]),
            "passed": float(report["passed"]),
        }

    def health_check(self) -> Dict[str, Any]:
        """Performs health check on the RAG module.

        Returns:
            Health status including dependency availability.
        """
        try:
            import faiss
            import sklearn
            import numpy
            return {
                "status": "healthy",
                "faiss_version": faiss.__version__ if hasattr(faiss, "__version__") else "available",
                "sklearn_version": sklearn.__version__,
                "numpy_version": numpy.__version__,
                "documents_indexed": self.engine.count_documents(),
            }
        except ImportError as e:
            return {"status": "unhealthy", "error": str(e)}
