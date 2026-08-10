"""
FAISS-based vector store with metadata filtering.
"""
from dataclasses import dataclass, field
import uuid
from typing import List, Dict, Any, Optional, Tuple
import os
import pickle

import numpy as np
import faiss

from shared.logging import get_logger
from shared.exceptions import PipelineError

logger = get_logger(__name__)

@dataclass
class VectorStoreEntry:
    """Represents an entry in the vector store."""
    vector: List[float]
    content: str
    metadata: Dict[str, Any]
    entry_id: str = field(default_factory=lambda: str(uuid.uuid4()))


class FAISSVectorStore:
    """FAISS-based vector store with metadata filtering."""
    
    def __init__(self, dimension: int, index_type: str = 'flat'):
        """
        Initializes the FAISSVectorStore.
        
        Args:
            dimension: The dimensionality of the vectors.
            index_type: Type of FAISS index ('flat' or 'ivf'). Defaults to 'flat'.
            
        Raises:
            ValueError: If an unknown index_type is provided.
        """
        self.dimension = dimension
        self.index_type = index_type.lower()
        
        if self.index_type == 'flat':
            self.index = faiss.IndexFlatL2(dimension)
        elif self.index_type == 'ivf':
            quantizer = faiss.IndexFlatL2(dimension)
            nlist = 10
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
            self.index.make_direct_map()
        else:
            raise ValueError(f"Unknown index type: {index_type}")
            
        self._entries: Dict[str, VectorStoreEntry] = {}
        self._id_to_index: Dict[str, int] = {}
        self._index_to_id: Dict[int, str] = {}
        
    def _add_single(self, entry: VectorStoreEntry) -> None:
        """Internal helper to add a single entry metadata mapping."""
        if len(entry.vector) != self.dimension:
            raise PipelineError(f"Vector dimension mismatch. Expected {self.dimension}, got {len(entry.vector)}")
            
        idx = self.index.ntotal
        self._entries[entry.entry_id] = entry
        self._id_to_index[entry.entry_id] = idx
        self._index_to_id[idx] = entry.entry_id
        
    def add(self, content: str, vector: List[float], metadata: Dict[str, Any]) -> str:
        """
        Adds a single entry to the vector store.
        
        Args:
            content: The text content.
            vector: The embedding vector.
            metadata: Associated metadata dictionary.
            
        Returns:
            The generated entry_id.
            
        Raises:
            PipelineError: If vector dimension doesn't match or addition fails.
        """
        entry = VectorStoreEntry(vector=vector, content=content, metadata=metadata)
        
        if self.index_type == 'ivf' and not self.index.is_trained:
            vec_np = np.array([vector], dtype=np.float32)
            self.index.train(vec_np)
            
        self._add_single(entry)
        
        vec_np = np.array([vector], dtype=np.float32)
        try:
            self.index.add(vec_np)
        except Exception as e:
            del self._entries[entry.entry_id]
            del self._id_to_index[entry.entry_id]
            del self._index_to_id[self.index.ntotal]
            raise PipelineError(f"Failed to add vector to FAISS index: {e}")
            
        return entry.entry_id
        
    def add_batch(self, contents: List[str], vectors: List[List[float]], metadata_list: List[Dict[str, Any]]) -> List[str]:
        """
        Adds a batch of entries to the vector store.
        
        Args:
            contents: List of text contents.
            vectors: List of embedding vectors.
            metadata_list: List of metadata dictionaries.
            
        Returns:
            List of generated entry_ids.
            
        Raises:
            PipelineError: If inputs have mismatched lengths or dimension mismatch.
        """
        n_items = len(contents)
        if len(vectors) != n_items or len(metadata_list) != n_items:
            raise PipelineError("Mismatched list lengths for add_batch")
            
        if n_items == 0:
            return []
            
        entries = []
        entry_ids = []
        
        for i in range(n_items):
            if len(vectors[i]) != self.dimension:
                raise PipelineError(f"Vector dimension mismatch at index {i}. Expected {self.dimension}, got {len(vectors[i])}")
            entry = VectorStoreEntry(vector=vectors[i], content=contents[i], metadata=metadata_list[i])
            entries.append(entry)
            entry_ids.append(entry.entry_id)
            
        vec_np = np.array(vectors, dtype=np.float32)
        
        if self.index_type == 'ivf' and not self.index.is_trained:
            self.index.train(vec_np)
            
        start_idx = self.index.ntotal
        try:
            self.index.add(vec_np)
        except Exception as e:
            raise PipelineError(f"Failed to add vectors to FAISS index: {e}")
            
        for i, entry in enumerate(entries):
            idx = start_idx + i
            self._entries[entry.entry_id] = entry
            self._id_to_index[entry.entry_id] = idx
            self._index_to_id[idx] = entry.entry_id
            
        return entry_ids

    def _apply_metadata_filter(self, entries: List[Tuple[VectorStoreEntry, float]], filter_dict: Dict[str, Any]) -> List[Tuple[VectorStoreEntry, float]]:
        """
        Applies a metadata filter to a list of entries.
        
        Args:
            entries: List of tuples containing VectorStoreEntry and distance.
            filter_dict: Dictionary of key-value pairs to match.
            
        Returns:
            Filtered list of entries.
        """
        filtered_entries = []
        for entry, dist in entries:
            match = True
            for key, value in filter_dict.items():
                if key not in entry.metadata or entry.metadata[key] != value:
                    match = False
                    break
            if match:
                filtered_entries.append((entry, dist))
        return filtered_entries

    def search(self, query_vector: List[float], top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None) -> List[Tuple[VectorStoreEntry, float]]:
        """
        Searches for the most similar vectors.
        
        Args:
            query_vector: The vector to search for.
            top_k: Number of nearest neighbors to retrieve. Defaults to 5.
            metadata_filter: Optional dictionary of metadata key-values to filter by.
            
        Returns:
            List of tuples (VectorStoreEntry, distance) sorted by distance.
            
        Raises:
            PipelineError: If query vector dimension mismatches.
        """
        if self.count() == 0:
            return []
            
        if len(query_vector) != self.dimension:
            raise PipelineError(f"Query vector dimension mismatch. Expected {self.dimension}, got {len(query_vector)}")
            
        search_k = top_k * 5 if metadata_filter else top_k
        search_k = min(search_k, self.count())
        
        vec_np = np.array([query_vector], dtype=np.float32)
        
        try:
            distances, indices = self.index.search(vec_np, search_k)
        except Exception as e:
            raise PipelineError(f"FAISS search failed: {e}")
            
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            entry_id = self._index_to_id.get(int(idx))
            if entry_id and entry_id in self._entries:
                entry = self._entries[entry_id]
                dist = float(distances[0][i])
                results.append((entry, dist))
                
        if metadata_filter:
            results = self._apply_metadata_filter(results, metadata_filter)
            
        return results[:top_k]
        
    def delete(self, entry_id: str) -> bool:
        """
        Deletes an entry from the vector store.
        
        Args:
            entry_id: The ID of the entry to delete.
            
        Returns:
            True if deleted, False if not found.
        """
        if entry_id not in self._entries:
            return False
            
        idx = self._id_to_index[entry_id]
        
        del self._entries[entry_id]
        del self._id_to_index[entry_id]
        del self._index_to_id[idx]
        return True
        
    def count(self) -> int:
        """Returns the number of entries in the store."""
        return len(self._entries)
        
    def save(self, path: str) -> None:
        """
        Saves the vector store to disk.
        
        Args:
            path: Base path to save the index and metadata.
            
        Raises:
            PipelineError: If saving fails.
        """
        try:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            faiss.write_index(self.index, f"{path}.index")
            
            with open(f"{path}.metadata.pkl", 'wb') as f:
                pickle.dump({
                    'entries': self._entries,
                    'id_to_index': self._id_to_index,
                    'index_to_id': self._index_to_id,
                    'dimension': self.dimension,
                    'index_type': self.index_type
                }, f)
        except Exception as e:
            raise PipelineError(f"Failed to save vector store: {e}")
            
    def load(self, path: str) -> None:
        """
        Loads the vector store from disk.
        
        Args:
            path: Base path to load the index and metadata from.
            
        Raises:
            PipelineError: If loading fails or dimensions/types mismatch.
        """
        try:
            self.index = faiss.read_index(f"{path}.index")
            
            with open(f"{path}.metadata.pkl", 'rb') as f:
                data = pickle.load(f)
                
            if data['dimension'] != self.dimension:
                raise PipelineError(f"Loaded index dimension ({data['dimension']}) mismatches current dimension ({self.dimension})")
                
            self._entries = data['entries']
            self._id_to_index = data['id_to_index']
            self._index_to_id = data['index_to_id']
            if data.get('index_type') != self.index_type:
                logger.warning(f"Loaded index type ({data.get('index_type')}) differs from initialized type ({self.index_type})")
                
        except FileNotFoundError as e:
            raise PipelineError(f"Vector store files not found at {path}: {e}")
        except Exception as e:
            raise PipelineError(f"Failed to load vector store: {e}")
