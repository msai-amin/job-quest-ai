"""FAISS vector index for efficient similarity search."""

import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import faiss

from ..schemas import Snippet

logger = logging.getLogger(__name__)


class FAISSIndex:
    """FAISS-based vector index for similarity search."""
    
    def __init__(self, dimension: int, index_type: str = "flat", normalize: bool = True):
        """Initialize FAISS index.
        
        Args:
            dimension: Dimension of the vectors
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
            normalize: Whether vectors are normalized
        """
        self.dimension = dimension
        self.index_type = index_type
        self.normalize = normalize
        self.index = None
        self.snippets: List[Snippet] = []
        self.metadata: Dict[str, Any] = {}
        
        self._create_index()
    
    def _create_index(self) -> None:
        """Create the FAISS index based on type."""
        try:
            if self.index_type == "flat":
                # Exact search, good for small datasets
                self.index = faiss.IndexFlatIP(self.dimension) if self.normalize else faiss.IndexFlatL2(self.dimension)
                
            elif self.index_type == "ivf":
                # Inverted file index, good for larger datasets
                nlist = min(100, max(1, self.dimension // 4))  # Number of clusters
                quantizer = faiss.IndexFlatIP(self.dimension) if self.normalize else faiss.IndexFlatL2(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
                
            elif self.index_type == "hnsw":
                # Hierarchical Navigable Small World, good balance of speed/accuracy
                self.index = faiss.IndexHNSWFlat(self.dimension, 32)  # 32 neighbors
                self.index.hnsw.efConstruction = 200
                self.index.hnsw.efSearch = 100
                
            else:
                raise ValueError(f"Unsupported index type: {self.index_type}")
            
            logger.info(f"Created FAISS index: {self.index_type} with dimension {self.dimension}")
            
        except Exception as e:
            logger.error(f"Failed to create FAISS index: {e}")
            raise Exception(f"Index creation failed: {e}")
    
    def add_snippets(self, snippets: List[Snippet], embeddings: np.ndarray) -> None:
        """Add snippets and their embeddings to the index.
        
        Args:
            snippets: List of text snippets
            embeddings: Numpy array of embeddings
            
        Raises:
            ValueError: If dimensions don't match or data is invalid
        """
        if not snippets or len(snippets) == 0:
            logger.warning("No snippets provided to add")
            return
        
        if embeddings.shape[0] != len(snippets):
            raise ValueError(f"Number of embeddings ({embeddings.shape[0]}) doesn't match number of snippets ({len(snippets)})")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension ({embeddings.shape[1]}) doesn't match index dimension ({self.dimension})")
        
        try:
            # Add embeddings to index
            if self.index_type == "ivf" and not self.index.is_trained:
                # Train IVF index if needed
                logger.info("Training IVF index...")
                self.index.train(embeddings)
            
            self.index.add(embeddings)
            
            # Store snippets
            self.snippets.extend(snippets)
            
            logger.info(f"Added {len(snippets)} snippets to index. Total: {len(self.snippets)}")
            
        except Exception as e:
            logger.error(f"Failed to add snippets to index: {e}")
            raise Exception(f"Failed to add snippets: {e}")
    
    def search(self, query_embedding: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors.
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            
        Returns:
            Tuple of (distances, indices)
        """
        if query_embedding.shape[0] != 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.shape[1] != self.dimension:
            raise ValueError(f"Query embedding dimension ({query_embedding.shape[1]}) doesn't match index dimension ({self.dimension})")
        
        try:
            # Search index
            distances, indices = self.index.search(query_embedding, min(k, len(self.snippets)))
            
            # Convert to 1D arrays
            distances = distances.flatten()
            indices = indices.flatten()
            
            # Filter out invalid indices
            valid_mask = indices >= 0
            distances = distances[valid_mask]
            indices = indices[valid_mask]
            
            logger.debug(f"Search returned {len(indices)} results")
            return distances, indices
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise Exception(f"Search failed: {e}")
    
    def get_snippets_by_indices(self, indices: np.ndarray) -> List[Snippet]:
        """Get snippets by their indices.
        
        Args:
            indices: Array of snippet indices
            
        Returns:
            List of snippets
        """
        try:
            snippets = []
            for idx in indices:
                if 0 <= idx < len(self.snippets):
                    snippets.append(self.snippets[idx])
                else:
                    logger.warning(f"Invalid index: {idx}")
            
            return snippets
            
        except Exception as e:
            logger.error(f"Failed to get snippets by indices: {e}")
            return []
    
    def search_snippets(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[Snippet, float]]:
        """Search and return snippets with scores.
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            distances, indices = self.search(query_embedding, k)
            snippets = self.get_snippets_by_indices(indices)
            
            # Convert distances to similarities if using L2 distance
            if not self.normalize and self.index_type != "flat":
                # Convert L2 distance to similarity (1 / (1 + distance))
                scores = 1.0 / (1.0 + distances)
            else:
                scores = distances
            
            # Create result list
            results = []
            for snippet, score in zip(snippets, scores):
                results.append((snippet, float(score)))
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to search snippets: {e}")
            return []
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the index.
        
        Returns:
            Dictionary with index statistics
        """
        try:
            stats = {
                "total_snippets": len(self.snippets),
                "dimension": self.dimension,
                "index_type": self.index_type,
                "normalize": self.normalize,
                "is_trained": getattr(self.index, 'is_trained', True),
                "ntotal": self.index.ntotal if hasattr(self.index, 'ntotal') else len(self.snippets)
            }
            
            # Add type-specific stats
            if self.index_type == "ivf":
                stats["nlist"] = self.index.nlist
                stats["nprobe"] = getattr(self.index, 'nprobe', 1)
            elif self.index_type == "hnsw":
                stats["max_level"] = self.index.hnsw.max_level
                stats["entry_point"] = self.index.hnsw.entry_point
                stats["ef_construction"] = self.index.hnsw.efConstruction
                stats["ef_search"] = self.index.hnsw.efSearch
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {}
    
    def save(self, filepath: Path) -> None:
        """Save the index to disk.
        
        Args:
            filepath: Path to save the index
        """
        try:
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, str(filepath))
            
            # Save snippets and metadata
            metadata_file = filepath.with_suffix('.pkl')
            metadata_data = {
                'snippets': self.snippets,
                'metadata': self.metadata,
                'dimension': self.dimension,
                'index_type': self.index_type,
                'normalize': self.normalize
            }
            
            with open(metadata_file, 'wb') as f:
                pickle.dump(metadata_data, f)
            
            logger.info(f"Index saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
            raise Exception(f"Index save failed: {e}")
    
    def load(self, filepath: Path) -> None:
        """Load the index from disk.
        
        Args:
            filepath: Path to load the index from
        """
        try:
            if not filepath.exists():
                raise FileNotFoundError(f"Index file not found: {filepath}")
            
            # Load FAISS index
            self.index = faiss.read_index(str(filepath))
            
            # Load snippets and metadata
            metadata_file = filepath.with_suffix('.pkl')
            if metadata_file.exists():
                with open(metadata_file, 'rb') as f:
                    metadata_data = pickle.load(f)
                
                self.snippets = metadata_data['snippets']
                self.metadata = metadata_data['metadata']
                self.dimension = metadata_data['dimension']
                self.index_type = metadata_data['index_type']
                self.normalize = metadata_data['normalize']
            
            logger.info(f"Index loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            raise Exception(f"Index load failed: {e}")
    
    def clear(self) -> None:
        """Clear all data from the index."""
        try:
            if self.index_type == "ivf":
                self.index.reset()
            else:
                # Recreate index for other types
                self._create_index()
            
            self.snippets.clear()
            self.metadata.clear()
            
            logger.info("Index cleared")
            
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            raise Exception(f"Index clear failed: {e}")
    
    def update_metadata(self, key: str, value: Any) -> None:
        """Update index metadata.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value
    
    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get index metadata.
        
        Args:
            key: Metadata key
            default: Default value if key not found
            
        Returns:
            Metadata value or default
        """
        return self.metadata.get(key, default)
