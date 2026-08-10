"""Three RAG use-case frontends sharing one retrieval engine.

Architecture Decision (ADR-003): One retrieval engine, three front-ends.
These three use cases are closely related and share the same underlying retrieval
pipeline, differentiated mainly by their UI framing and document scope.
"""
import time
from typing import Dict, Any, List, Optional

from shared.logging import get_logger
from rag.retrieval_engine import RetrievalEngine, RetrievalResult, Citation

logger = get_logger(__name__)


class KnowledgeAssistant:
    """Enterprise Knowledge Base Q&A frontend.

    Provides conversational-style answers with inline citation references
    from the enterprise knowledge base. Standard maturity.
    """

    def __init__(self, engine: RetrievalEngine) -> None:
        """Initializes KnowledgeAssistant.

        Args:
            engine: The shared retrieval engine instance.
        """
        self.engine = engine

    def query(self, query_text: str, **kwargs: Any) -> Dict[str, Any]:
        """Queries the knowledge base and formats a conversational response.

        Args:
            query_text: The question to answer.
            **kwargs: Additional arguments (top_k, metadata_filter).

        Returns:
            Structured response with answer, inline citations, sources,
            confidence, and assistant_note.
        """
        top_k = kwargs.get("top_k", 5)
        metadata_filter = kwargs.get("metadata_filter", None)

        retrieval_result = self.engine.retrieve(
            query=query_text, top_k=top_k, metadata_filter=metadata_filter
        )

        answer = "Based on the retrieved documents:\n"
        citation_dicts: List[Dict[str, Any]] = []
        sources: List[str] = []

        for i, citation in enumerate(retrieval_result.citations, 1):
            answer += f"[{i}] {citation.content_snippet}...\n"
            citation_dicts.append({
                "source": citation.source,
                "chunk_id": citation.chunk_id,
                "content_snippet": citation.content_snippet,
                "relevance_score": citation.relevance_score,
                "page_number": citation.page_number,
            })
            if citation.source not in sources:
                sources.append(citation.source)

        return {
            "answer": answer,
            "citations": citation_dicts,
            "sources": sources,
            "confidence": retrieval_result.confidence,
            "assistant_note": f"This answer is based on {len(sources)} retrieved sources.",
        }


class DocumentSearcher:
    """Intelligent Document Search frontend.

    Finds and ranks relevant documents/passages by relevance score.
    Standard maturity.
    """

    def __init__(self, engine: RetrievalEngine) -> None:
        """Initializes DocumentSearcher.

        Args:
            engine: The shared retrieval engine instance.
        """
        self.engine = engine

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Searches for relevant documents or passages.

        Args:
            query_text: The search query.
            top_k: Number of results to retrieve.
            metadata_filter: Optional metadata filters.

        Returns:
            Ranked list of matching passages with source documents and relevance.
        """
        retrieval_result = self.engine.retrieve(
            query=query_text, top_k=top_k, metadata_filter=metadata_filter
        )

        results: List[Dict[str, Any]] = []
        for citation in retrieval_result.citations:
            results.append({
                "content": citation.content_snippet,
                "source": citation.source,
                "relevance_score": citation.relevance_score,
                "metadata": {
                    "chunk_id": citation.chunk_id,
                    "page_number": citation.page_number,
                },
            })

        return {
            "results": results,
            "total_results": len(results),
            "query": query_text,
        }


class MultiDocQA:
    """Multi-document Question Answering frontend.

    Synthesizes answers across multiple documents with explicit
    source attribution per claim. Standard maturity.
    """

    def __init__(self, engine: RetrievalEngine) -> None:
        """Initializes MultiDocQA.

        Args:
            engine: The shared retrieval engine instance.
        """
        self.engine = engine

    def answer(
        self,
        question: str,
        document_paths: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Synthesizes answers across multiple documents.

        If document_paths are provided, ingests them before retrieval.

        Args:
            question: The question to answer.
            document_paths: Optional paths to documents to ingest first.
            top_k: Number of results to retrieve.

        Returns:
            Answer with cross-document synthesis and source attribution.
        """
        if document_paths:
            for doc_path in document_paths:
                ext = doc_path.rsplit(".", 1)[-1].lower() if "." in doc_path else "text"
                doc_type_map = {"txt": "text", "md": "markdown", "pdf": "pdf"}
                doc_type = doc_type_map.get(ext, "text")
                self.engine.ingest_document(doc_path, doc_type)

        retrieval_result = self.engine.retrieve(query=question, top_k=top_k)

        citation_dicts: List[Dict[str, Any]] = []
        sources: List[str] = []
        for c in retrieval_result.citations:
            citation_dicts.append({
                "source": c.source,
                "chunk_id": c.chunk_id,
                "content_snippet": c.content_snippet,
                "relevance_score": c.relevance_score,
                "page_number": c.page_number,
            })
            if c.source not in sources:
                sources.append(c.source)

        answer = "Synthesized answer across documents:\n"
        for i, c in enumerate(retrieval_result.citations, 1):
            answer += f"[{i}] From '{c.source}': {c.content_snippet}\n"

        return {
            "answer": answer,
            "citations": citation_dicts,
            "sources": sources,
            "cross_document_synthesis": len(sources) > 1,
            "documents_used": len(sources),
            "confidence": retrieval_result.confidence,
        }
