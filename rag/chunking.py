"""
Text chunking strategies for splitting documents into retrieval-appropriate chunks.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List
import re

from rag.document_loaders import DocumentChunk
from shared.logging import get_logger

logger = get_logger(__name__)

class ChunkingStrategy(ABC):
    """
    Abstract base class for chunking strategies.
    """
    @abstractmethod
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[DocumentChunk]:
        """
        Split text into chunks.

        Args:
            text (str): The text to split.
            metadata (Dict[str, Any]): Metadata to attach to chunks.

        Returns:
            List[DocumentChunk]: A list of document chunks.
        """
        pass

class FixedSizeChunker(ChunkingStrategy):
    """
    Splits text by a fixed character count with overlap.
    """
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[DocumentChunk]:
        if not text:
            return []
            
        chunks = []
        i = 0
        chunk_id = 0
        
        while i < len(text):
            end_idx = min(i + self.chunk_size, len(text))
            chunk_content = text[i:end_idx]
            
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_id"] = chunk_id
            
            chunks.append(DocumentChunk(
                content=chunk_content,
                metadata=chunk_metadata
            ))
            
            if end_idx == len(text):
                break
                
            i += self.chunk_size - self.overlap
            chunk_id += 1
            
        return chunks

class SentenceChunker(ChunkingStrategy):
    """
    Splits text by sentence boundaries, merging short sentences until reaching target size.
    """
    def __init__(self, target_chunk_size: int = 512):
        self.target_chunk_size = target_chunk_size

    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[DocumentChunk]:
        if not text:
            return []
            
        chunks = []
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        current_chunk_text = ""
        chunk_id = 0
        
        for sentence in sentences:
            if not sentence.strip():
                continue
                
            if len(current_chunk_text) + len(sentence) > self.target_chunk_size and current_chunk_text:
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_id"] = chunk_id
                chunks.append(DocumentChunk(
                    content=current_chunk_text.strip(),
                    metadata=chunk_metadata
                ))
                current_chunk_text = sentence + " "
                chunk_id += 1
            else:
                current_chunk_text += sentence + " "
                
        if current_chunk_text.strip():
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_id"] = chunk_id
            chunks.append(DocumentChunk(
                content=current_chunk_text.strip(),
                metadata=chunk_metadata
            ))
            
        return chunks

class RecursiveChunker(ChunkingStrategy):
    """
    Recursively tries splitting by smaller units until chunks are under max_chunk_size.
    """
    def __init__(self, max_chunk_size: int = 512):
        self.max_chunk_size = max_chunk_size
        self.separators = ['\n\n', '\n', '. ', ' ', '']

    def _split_recursively(self, text: str, separator_idx: int) -> List[str]:
        if len(text) <= self.max_chunk_size:
            return [text]
            
        if separator_idx >= len(self.separators):
            # Base case: split by character if all separators fail
            return [text[i:i+self.max_chunk_size] for i in range(0, len(text), self.max_chunk_size)]
            
        separator = self.separators[separator_idx]
        
        if separator == '':
            splits = [text[i:i+self.max_chunk_size] for i in range(0, len(text), self.max_chunk_size)]
        else:
            splits = text.split(separator)
            
        merged_splits = []
        current_split = ""
        
        for split in splits:
            if separator == '':
                merged_splits.append(split)
            else:
                # Add separator back except for the last item (if it's not empty)
                content_to_add = split + separator
                
                if len(current_split) + len(content_to_add) <= self.max_chunk_size:
                    current_split += content_to_add
                else:
                    if current_split:
                        merged_splits.append(current_split)
                    
                    if len(content_to_add) <= self.max_chunk_size:
                        current_split = content_to_add
                    else:
                        # If a single split is still too large, recursively split it with next separator
                        sub_splits = self._split_recursively(content_to_add, separator_idx + 1)
                        merged_splits.extend(sub_splits[:-1])
                        current_split = sub_splits[-1] if sub_splits else ""
                        
        if current_split:
            merged_splits.append(current_split)
            
        # Clean up empty strings or whitespace
        return [s.strip() for s in merged_splits if s.strip()]

    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[DocumentChunk]:
        if not text:
            return []
            
        raw_chunks = self._split_recursively(text, 0)
        
        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_id"] = i
            chunks.append(DocumentChunk(
                content=chunk_text,
                metadata=chunk_metadata
            ))
            
        return chunks

class ChunkerFactory:
    """
    Factory for creating chunking strategies.
    """
    @staticmethod
    def create_chunker(strategy: str, **kwargs) -> ChunkingStrategy:
        """
        Create a chunker for the given strategy.

        Args:
            strategy (str): Type of strategy ('fixed', 'sentence', 'recursive').
            **kwargs: Additional arguments for the chunker.

        Returns:
            ChunkingStrategy: The corresponding chunker.
            
        Raises:
            ValueError: If strategy is not supported.
        """
        strategy = strategy.lower()
        if strategy == 'fixed':
            return FixedSizeChunker(**kwargs)
        elif strategy == 'sentence':
            return SentenceChunker(**kwargs)
        elif strategy == 'recursive':
            return RecursiveChunker(**kwargs)
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")
