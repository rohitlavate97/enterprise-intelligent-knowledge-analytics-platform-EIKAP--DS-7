"""
Embedding generation for the RAG pipeline.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from shared.logging import get_logger

logger = get_logger(__name__)

class BaseEmbedder(ABC):
    """Abstract base class for embedders."""
    
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Embeds a single text string."""
        pass
        
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of text strings."""
        pass
        
    @abstractmethod
    def dimension(self) -> int:
        """Returns the dimension of the embeddings."""
        pass


class TfidfEmbedder(BaseEmbedder):
    """Embedder using scikit-learn TfidfVectorizer."""
    
    def __init__(self, max_features: int = 256):
        """
        Initializes the TfidfEmbedder.
        
        Args:
            max_features: Maximum number of features to use. Defaults to 256.
        """
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.is_fitted = False
        
    def fit(self, texts: List[str]) -> None:
        """
        Fits the vectorizer on the provided texts.
        
        Args:
            texts: List of strings to fit the vectorizer on.
        """
        self.vectorizer.fit(texts)
        self.is_fitted = True
        
    def embed_text(self, text: str) -> List[float]:
        """
        Embeds a single text string.
        
        Args:
            text: Text to embed.
            
        Returns:
            List of floats representing the embedding.
        """
        if not self.is_fitted:
            self.fit([text])
            logger.warning("TfidfEmbedder was not fitted. Auto-fitted on single input text.")
        
        vector = self.vectorizer.transform([text]).toarray()[0]
        # Pad with zeros if less than max_features
        if len(vector) < self.max_features:
            vector = np.pad(vector, (0, self.max_features - len(vector)))
        return vector.tolist()
        
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a batch of text strings.
        
        Args:
            texts: List of texts to embed.
            
        Returns:
            List of embedding vectors.
        """
        if not self.is_fitted:
            self.fit(texts)
            logger.warning("TfidfEmbedder was not fitted. Auto-fitted on batch input.")
            
        vectors = self.vectorizer.transform(texts).toarray()
        
        # Pad if less than max_features
        if vectors.shape[1] < self.max_features:
             vectors = np.pad(vectors, ((0, 0), (0, self.max_features - vectors.shape[1])))
             
        return vectors.tolist()
        
    def dimension(self) -> int:
        """Returns the dimension of the embeddings."""
        return self.max_features


class DenseEmbedder(BaseEmbedder):
    """Embedder using a hashing-based approach for offline use."""
    
    def __init__(self, dimension: int = 256):
        """
        Initializes the DenseEmbedder.
        
        Args:
            dimension: Dimension of the embeddings. Defaults to 256.
        """
        self._dimension = dimension
        
    def _generate_embedding(self, text: str) -> List[float]:
        """Generates deterministic embedding for a single text based on its hash."""
        # Hash the text to get a seed
        hash_obj = hashlib.sha256(text.encode('utf-8'))
        # Convert first 8 bytes of hash to an integer seed
        seed = int.from_bytes(hash_obj.digest()[:8], byteorder='big')
        
        # Seed numpy random generator for deterministic output
        rng = np.random.default_rng(seed)
        
        # Generate random vector
        vector = rng.standard_normal(self._dimension)
        
        # Unit-normalize the vector
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
            
        return vector.tolist()

    def embed_text(self, text: str) -> List[float]:
        """
        Embeds a single text string deterministically.
        
        Args:
            text: Text to embed.
            
        Returns:
            List of floats representing the embedding.
        """
        return self._generate_embedding(text)
        
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a batch of text strings deterministically.
        
        Args:
            texts: List of texts to embed.
            
        Returns:
            List of embedding vectors.
        """
        return [self._generate_embedding(text) for text in texts]
        
    def dimension(self) -> int:
        """Returns the dimension of the embeddings."""
        return self._dimension


class EmbedderFactory:
    """Factory for creating embedders."""
    
    @staticmethod
    def create_embedder(embedder_type: str, **kwargs) -> BaseEmbedder:
        """
        Creates an embedder of the specified type.
        
        Args:
            embedder_type: Type of embedder to create ('tfidf' or 'dense').
            **kwargs: Additional arguments for the embedder constructor.
            
        Returns:
            An instance of BaseEmbedder.
            
        Raises:
            ValueError: If an unknown embedder_type is provided.
        """
        embedder_type = embedder_type.lower()
        if embedder_type == 'tfidf':
            return TfidfEmbedder(**kwargs)
        elif embedder_type == 'dense':
            return DenseEmbedder(**kwargs)
        else:
            raise ValueError(f"Unknown embedder type: {embedder_type}")
