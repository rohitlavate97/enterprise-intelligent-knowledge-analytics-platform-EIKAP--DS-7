"""Core retrieval engine with citation support.

This is the shared backbone powering all three RAG use cases:
Enterprise Knowledge Assistant, Intelligent Document Search, and Multi-document QA.
Architecture Decision: One retrieval engine, three front-ends — see ADR-003.
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import os

from rag.document_loaders import DocumentChunk, DocumentLoaderFactory
from rag.chunking import ChunkerFactory
from rag.embeddings import BaseEmbedder, EmbedderFactory
from rag.vector_store import FAISSVectorStore
from rag.prompt_injection import PromptInjectionDefender
from shared.logging import get_logger
from shared.exceptions import PipelineError, GroundingViolationError, PromptInjectionError

logger = get_logger(__name__)


@dataclass
class Citation:
    """Represents a citation tracing a claim back to its source chunk.

    Mandatory per the Universal Module Contract's grounding requirement:
    every factual claim must trace to a specific retrieved source/chunk.
    """
    source: str
    chunk_id: str
    content_snippet: str
    relevance_score: float
    page_number: Optional[int] = None


@dataclass
class RetrievalResult:
    """Structured result from the retrieval engine."""
    answer: str
    citations: List[Citation]
    sources: List[str]
    confidence: float
    query: str
    num_chunks_retrieved: int


class RetrievalEngine:
    """Core retrieval engine with citation support and prompt injection defense.

    Provides document ingestion (load → chunk → embed → store) and
    retrieval (query → defend → embed → search → cite → answer) pipelines.
    """

    def __init__(
        self,
        embedder_type: str = "dense",
        chunking_strategy: str = "recursive",
        chunk_size: int = 512,
        embedding_dimension: int = 256,
        top_k: int = 5,
    ) -> None:
        """Initializes the RetrievalEngine.

        Args:
            embedder_type: Type of embedder to use ('dense' or 'tfidf').
            chunking_strategy: Strategy for chunking text ('fixed', 'sentence', 'recursive').
            chunk_size: Maximum size of each chunk in characters.
            embedding_dimension: Dimension of embedding vectors.
            top_k: Default number of top results to retrieve.
        """
        self.top_k = top_k
        self.embedding_dimension = embedding_dimension

        if chunking_strategy == "fixed":
            self.chunker = ChunkerFactory.create_chunker(chunking_strategy, chunk_size=chunk_size)
        elif chunking_strategy == "sentence":
            self.chunker = ChunkerFactory.create_chunker(
                chunking_strategy, target_chunk_size=chunk_size
            )
        else:
            self.chunker = ChunkerFactory.create_chunker(
                chunking_strategy, max_chunk_size=chunk_size
            )

        if embedder_type == "tfidf":
            self.embedder = EmbedderFactory.create_embedder(
                embedder_type, max_features=embedding_dimension
            )
        else:
            self.embedder = EmbedderFactory.create_embedder(
                embedder_type, dimension=embedding_dimension
            )

        self.vector_store = FAISSVectorStore(dimension=embedding_dimension)
        self.defender = PromptInjectionDefender()
        logger.info(
            "Initialized RetrievalEngine",
            embedder_type=embedder_type,
            chunking_strategy=chunking_strategy,
            embedding_dimension=embedding_dimension,
        )

    def ingest_document(self, file_path: str, doc_type: str = "text") -> int:
        """Loads, chunks, embeds, and stores a single document.

        Args:
            file_path: Path to the document file.
            doc_type: Type of document ('text', 'markdown', 'pdf').

        Returns:
            Number of chunks ingested.

        Raises:
            PipelineError: If document ingestion fails.
        """
        try:
            loader = DocumentLoaderFactory.create_loader(doc_type)
            raw_chunks = loader.load(file_path)

            total_chunks = 0
            for raw_chunk in raw_chunks:
                chunks = self.chunker.chunk(raw_chunk.content, raw_chunk.metadata)

                if not chunks:
                    continue

                contents = [c.content for c in chunks]
                metadatas = [c.metadata for c in chunks]
                vectors = self.embedder.embed_batch(contents)

                self.vector_store.add_batch(
                    contents=contents,
                    vectors=vectors,
                    metadata_list=metadatas,
                )
                total_chunks += len(chunks)

            logger.info("Ingested document", file_path=file_path, chunks=total_chunks)
            return total_chunks
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Error ingesting document", file_path=file_path, error=str(e))
            raise PipelineError(f"Failed to ingest document {file_path}: {e}")

    def ingest_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        """Directly ingests raw text (chunked and embedded).

        Args:
            text: Raw text to ingest.
            metadata: Optional metadata dictionary to attach to chunks.

        Returns:
            Number of chunks ingested.

        Raises:
            PipelineError: If text ingestion fails.
        """
        try:
            base_metadata = metadata or {"source": "raw_text"}
            chunks = self.chunker.chunk(text, base_metadata)

            if not chunks:
                return 0

            contents = [c.content for c in chunks]
            metadatas = [c.metadata for c in chunks]
            vectors = self.embedder.embed_batch(contents)

            self.vector_store.add_batch(
                contents=contents,
                vectors=vectors,
                metadata_list=metadatas,
            )
            logger.info("Ingested raw text", chunks=len(chunks))
            return len(chunks)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Error ingesting text", error=str(e))
            raise PipelineError(f"Failed to ingest text: {e}")

    def ingest_batch(
        self, file_paths: List[str], doc_types: Optional[List[str]] = None
    ) -> int:
        """Ingests multiple documents.

        Args:
            file_paths: List of file paths to ingest.
            doc_types: Optional list of document types (defaults to 'text' for all).

        Returns:
            Total number of chunks ingested across all documents.
        """
        total = 0
        if doc_types is None:
            doc_types = ["text"] * len(file_paths)

        for path, dt in zip(file_paths, doc_types):
            total += self.ingest_document(path, dt)
        return total

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResult:
        """Retrieves relevant chunks and builds a cited answer for a query.

        Pipeline:
        1. Prompt injection defense (raises PromptInjectionError if detected)
        2. Embed query
        3. Search vector store
        4. Build citations from results
        5. Synthesize answer with citation markers [1], [2], etc.
        6. Validate grounding — every citation traces to a real chunk

        Args:
            query: The search query.
            top_k: Number of results to return (overrides default).
            metadata_filter: Optional metadata key-value pairs to filter results.

        Returns:
            RetrievalResult with answer, citations, sources, and confidence.

        Raises:
            PromptInjectionError: If prompt injection is detected in the query.
            GroundingViolationError: If a citation cannot be verified.
        """
        self.defender.defend(query)

        k = top_k if top_k is not None else self.top_k
        query_vector = self.embedder.embed_text(query)

        results = self.vector_store.search(
            query_vector=query_vector,
            top_k=k,
            metadata_filter=metadata_filter,
        )

        citations: List[Citation] = []
        sources_set: set[str] = set()
        answer_parts: List[str] = []
        total_relevance = 0.0

        for i, (entry, distance) in enumerate(results):
            source = entry.metadata.get("source", "Unknown")
            chunk_id = entry.metadata.get("chunk_id", str(i))
            page_number = entry.metadata.get("page_number")

            if not entry.content:
                raise GroundingViolationError(
                    f"Retrieved chunk {chunk_id} has no text content — "
                    "grounding cannot be verified."
                )

            snippet = entry.content[:200]
            relevance_score = max(0.0, 1.0 / (1.0 + distance))

            citations.append(
                Citation(
                    source=source,
                    chunk_id=chunk_id,
                    content_snippet=snippet,
                    relevance_score=relevance_score,
                    page_number=page_number,
                )
            )
            sources_set.add(source)
            answer_parts.append(f"{entry.content} [{i + 1}]")
            total_relevance += relevance_score

        answer = " ".join(answer_parts) if answer_parts else "No relevant information found."
        confidence = (total_relevance / len(results)) if results else 0.0

        return RetrievalResult(
            answer=answer,
            citations=citations,
            sources=list(sources_set),
            confidence=confidence,
            query=query,
            num_chunks_retrieved=len(results),
        )

    def count_documents(self) -> int:
        """Returns the number of chunks stored in the vector store."""
        return self.vector_store.count()

    def clear(self) -> None:
        """Resets the vector store, removing all ingested documents."""
        self.vector_store = FAISSVectorStore(dimension=self.embedding_dimension)
        logger.info("Cleared vector store")
