from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class RAGInput(BaseModel):
    """Input schema for RAG module."""
    task: str = Field(default="knowledge_assistant", description="RAG task type: knowledge_assistant, document_search, multi_doc_qa")
    query: str = Field(default="", description="The query to answer")
    document_paths: List[str] = Field(default_factory=list, description="Paths to documents to ingest")
    raw_texts: List[str] = Field(default_factory=list, description="Raw texts to ingest")
    top_k: int = Field(default=5, description="Number of results to retrieve")
    metadata_filter: Optional[Dict[str, Any]] = Field(default=None, description="Metadata filter")

class RAGCitation(BaseModel):
    """Citation schema."""
    source: str
    chunk_id: str
    content_snippet: str
    relevance_score: float
    page_number: Optional[int] = None

class RAGOutput(BaseModel):
    """Output schema for RAG module."""
    task: str
    answer: str
    citations: List[RAGCitation] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    num_chunks_retrieved: int = 0
    execution_time_ms: float = 0.0
