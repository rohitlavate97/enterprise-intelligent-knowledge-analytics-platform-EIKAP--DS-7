"""EIKAP RAG Platform Module.

Provides retrieval-augmented generation pipelines with three use-case frontends
sharing a single retrieval engine:
1. Enterprise Knowledge Assistant
2. Intelligent Document Search
3. Multi-document Question Answering
"""
from rag.document_loaders import (
    DocumentChunk,
    BaseDocumentLoader,
    TextFileLoader,
    MarkdownLoader,
    PDFTextLoader,
    DocumentLoaderFactory,
)
from rag.chunking import (
    ChunkingStrategy,
    FixedSizeChunker,
    SentenceChunker,
    RecursiveChunker,
    ChunkerFactory,
)
from rag.embeddings import (
    BaseEmbedder,
    TfidfEmbedder,
    DenseEmbedder,
    EmbedderFactory,
)
from rag.vector_store import (
    VectorStoreEntry,
    FAISSVectorStore,
)
from rag.prompt_injection import PromptInjectionDefender
from rag.retrieval_engine import (
    Citation,
    RetrievalResult,
    RetrievalEngine,
)
from rag.use_cases import (
    KnowledgeAssistant,
    DocumentSearcher,
    MultiDocQA,
)
from rag.evaluation import (
    EvaluationCase,
    RAGEvaluationHarness,
)
from rag.schemas import RAGInput, RAGOutput, RAGCitation
from rag.module import RAGModule

__all__ = [
    # Document Loading
    "DocumentChunk",
    "BaseDocumentLoader",
    "TextFileLoader",
    "MarkdownLoader",
    "PDFTextLoader",
    "DocumentLoaderFactory",
    # Chunking
    "ChunkingStrategy",
    "FixedSizeChunker",
    "SentenceChunker",
    "RecursiveChunker",
    "ChunkerFactory",
    # Embeddings
    "BaseEmbedder",
    "TfidfEmbedder",
    "DenseEmbedder",
    "EmbedderFactory",
    # Vector Store
    "VectorStoreEntry",
    "FAISSVectorStore",
    # Security
    "PromptInjectionDefender",
    # Retrieval Engine
    "Citation",
    "RetrievalResult",
    "RetrievalEngine",
    # Use Cases
    "KnowledgeAssistant",
    "DocumentSearcher",
    "MultiDocQA",
    # Evaluation
    "EvaluationCase",
    "RAGEvaluationHarness",
    # Schemas
    "RAGInput",
    "RAGOutput",
    "RAGCitation",
    # Module
    "RAGModule",
]
