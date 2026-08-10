"""
Document loaders for ingesting text, markdown, and basic PDF files into the RAG pipeline.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
import os
import re
import datetime

from shared.logging import get_logger
from shared.exceptions import DataLoadError

logger = get_logger(__name__)

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None
    logger.warning("PyPDF2 not found. PDFTextLoader will use simple text extraction fallback.")

@dataclass
class DocumentChunk:
    """
    Represents a chunk of text with associated metadata.
    """
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

class BaseDocumentLoader(ABC):
    """
    Abstract base class for document loaders.
    """
    
    @abstractmethod
    def load(self, source: str) -> List[DocumentChunk]:
        """
        Load a document from a file source.

        Args:
            source (str): The path to the file.

        Returns:
            List[DocumentChunk]: A list of document chunks.
            
        Raises:
            DataLoadError: If the file cannot be loaded.
        """
        pass

    def load_directory(self, directory: str) -> List[DocumentChunk]:
        """
        Load all supported documents from a directory.

        Args:
            directory (str): The path to the directory.

        Returns:
            List[DocumentChunk]: A list of document chunks.
            
        Raises:
            DataLoadError: If the directory cannot be loaded.
        """
        if not os.path.isdir(directory):
            raise DataLoadError(f"Directory not found: {directory}")
            
        chunks = []
        for root, _, files in os.walk(directory):
            for file in files:
                filepath = os.path.join(root, file)
                try:
                    chunks.extend(self.load(filepath))
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")
        return chunks

class TextFileLoader(BaseDocumentLoader):
    """
    Loads text files and splits them into paragraphs.
    """
    def load(self, source: str) -> List[DocumentChunk]:
        if not os.path.exists(source):
            raise DataLoadError(f"File not found: {source}")
            
        chunks = []
        try:
            with open(source, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if not content.strip():
                logger.warning(f"Empty file: {source}")
                return []
                
            paragraphs = re.split(r'\n\n+', content)
            
            for i, p in enumerate(paragraphs):
                p = p.strip()
                if p:
                    chunks.append(DocumentChunk(
                        content=p,
                        metadata={
                            "source": source,
                            "chunk_id": f"chunk_{i}",
                            "doc_type": "text",
                            "timestamp": datetime.datetime.now().isoformat()
                        }
                    ))
        except Exception as e:
            raise DataLoadError(f"Error loading text file {source}: {e}")
            
        return chunks

class MarkdownLoader(BaseDocumentLoader):
    """
    Loads markdown files and splits them by heading sections.
    """
    def load(self, source: str) -> List[DocumentChunk]:
        if not os.path.exists(source):
            raise DataLoadError(f"File not found: {source}")
            
        chunks = []
        try:
            with open(source, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if not content.strip():
                logger.warning(f"Empty file: {source}")
                return []
                
            # Split by headings
            sections = re.split(r'(?m)^(#{1,6}\s+.*$)', content)
            
            current_heading = "Unknown Section"
            
            # The first element might be content before any heading
            if sections[0].strip():
                chunks.append(DocumentChunk(
                    content=sections[0].strip(),
                    metadata={
                        "source": source,
                        "chunk_id": "chunk_0",
                        "doc_type": "markdown",
                        "title": current_heading,
                        "timestamp": datetime.datetime.now().isoformat()
                    }
                ))
                
            chunk_count = len(chunks)
            for i in range(1, len(sections), 2):
                heading = sections[i].strip()
                text = sections[i+1].strip() if i+1 < len(sections) else ""
                
                if text:
                    chunks.append(DocumentChunk(
                        content=text,
                        metadata={
                            "source": source,
                            "chunk_id": f"chunk_{chunk_count}",
                            "doc_type": "markdown",
                            "title": heading,
                            "timestamp": datetime.datetime.now().isoformat()
                        }
                    ))
                    chunk_count += 1
                    
        except Exception as e:
            raise DataLoadError(f"Error loading markdown file {source}: {e}")
            
        return chunks

class PDFTextLoader(BaseDocumentLoader):
    """
    Loads PDF files and extracts text.
    """
    def load(self, source: str) -> List[DocumentChunk]:
        if not os.path.exists(source):
            raise DataLoadError(f"File not found: {source}")
            
        chunks = []
        try:
            if PyPDF2:
                with open(source, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    for i, page in enumerate(reader.pages):
                        text = page.extract_text()
                        if text and text.strip():
                            chunks.append(DocumentChunk(
                                content=text.strip(),
                                metadata={
                                    "source": source,
                                    "chunk_id": f"page_{i}",
                                    "page_number": i + 1,
                                    "doc_type": "pdf",
                                    "timestamp": datetime.datetime.now().isoformat()
                                }
                            ))
            else:
                logger.warning(f"PyPDF2 not installed. Attempting basic text extraction for {source}.")
                with open(source, 'rb') as f:
                    content = f.read().decode('utf-8', errors='ignore')
                    chunks.append(DocumentChunk(
                        content=content.strip()[:1000] + "\n... (Content truncated. Install PyPDF2 for proper extraction)",
                        metadata={
                            "source": source,
                            "chunk_id": "fallback_0",
                            "doc_type": "pdf",
                            "timestamp": datetime.datetime.now().isoformat()
                        }
                    ))
        except Exception as e:
            raise DataLoadError(f"Error loading PDF file {source}: {e}")
            
        if not chunks:
            logger.warning(f"No text extracted from PDF: {source}")
            
        return chunks

class DocumentLoaderFactory:
    """
    Factory for creating document loaders based on type.
    """
    @staticmethod
    def create_loader(doc_type: str) -> BaseDocumentLoader:
        """
        Create a document loader for the given type.

        Args:
            doc_type (str): Type of document ('text', 'markdown', 'pdf').

        Returns:
            BaseDocumentLoader: The corresponding document loader.
            
        Raises:
            ValueError: If doc_type is not supported.
        """
        doc_type = doc_type.lower()
        if doc_type == 'text':
            return TextFileLoader()
        elif doc_type == 'markdown':
            return MarkdownLoader()
        elif doc_type == 'pdf':
            return PDFTextLoader()
        else:
            raise ValueError(f"Unsupported document type: {doc_type}")
