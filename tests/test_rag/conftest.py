"""Fixtures for RAG module tests."""
import pytest
import os
import tempfile

from rag.document_loaders import DocumentChunk, TextFileLoader, MarkdownLoader, DocumentLoaderFactory
from rag.chunking import FixedSizeChunker, SentenceChunker, RecursiveChunker, ChunkerFactory
from rag.embeddings import TfidfEmbedder, DenseEmbedder, EmbedderFactory
from rag.vector_store import FAISSVectorStore, VectorStoreEntry
from rag.prompt_injection import PromptInjectionDefender
from rag.retrieval_engine import RetrievalEngine
from rag.use_cases import KnowledgeAssistant, DocumentSearcher, MultiDocQA
from rag.evaluation import RAGEvaluationHarness, EvaluationCase
from rag.module import RAGModule


@pytest.fixture
def sample_text():
    return (
        "EIKAP is the Enterprise Intelligent Knowledge Analytics Platform. "
        "It provides unified analytics across 15 business modules including "
        "machine learning, deep learning, NLP, and computer vision."
    )


@pytest.fixture
def sample_texts():
    return [
        "Python is widely used in data science and machine learning.",
        "FAISS is a library for efficient similarity search and clustering of dense vectors.",
        "RAG combines retrieval with generation for grounded question answering.",
    ]


@pytest.fixture
def sample_document_content():
    return (
        "# EIKAP Overview\n\n"
        "EIKAP is an enterprise platform.\n\n"
        "## Architecture\n\n"
        "It uses clean architecture and hexagonal design.\n\n"
        "## Modules\n\n"
        "There are 15 business use case modules.\n"
    )


@pytest.fixture
def temp_text_file(sample_text, tmp_path):
    filepath = tmp_path / "sample.txt"
    filepath.write_text(sample_text, encoding="utf-8")
    return str(filepath)


@pytest.fixture
def temp_markdown_file(sample_document_content, tmp_path):
    filepath = tmp_path / "sample.md"
    filepath.write_text(sample_document_content, encoding="utf-8")
    return str(filepath)


@pytest.fixture
def dense_embedder():
    return DenseEmbedder(dimension=64)


@pytest.fixture
def tfidf_embedder():
    return TfidfEmbedder(max_features=64)


@pytest.fixture
def vector_store():
    return FAISSVectorStore(dimension=64)


@pytest.fixture
def prompt_defender():
    return PromptInjectionDefender()


@pytest.fixture
def retrieval_engine():
    return RetrievalEngine(embedding_dimension=64, top_k=3)


@pytest.fixture
def populated_engine(retrieval_engine, sample_texts):
    for text in sample_texts:
        retrieval_engine.ingest_text(text)
    return retrieval_engine


@pytest.fixture
def rag_module():
    return RAGModule(embedding_dimension=64, top_k=3)
