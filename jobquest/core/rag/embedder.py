"""Sentence transformer embedder for text vectorization."""

import logging
from typing import List, Union, Optional
import numpy as np

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    """Sentence transformer-based text embedder."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        """Initialize the embedder.
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.device = device
        
        try:
            logger.info(f"Loading sentence transformer model: {model_name}")
            self.model = SentenceTransformer(model_name, device=device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"Failed to load sentence transformer model: {e}")
            raise Exception(f"Model loading failed: {e}")
    
    def encode(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """Encode texts to embeddings.
        
        Args:
            texts: Single text string or list of text strings
            normalize: Whether to normalize embeddings to unit vectors
            
        Returns:
            Numpy array of embeddings
        """
        try:
            if isinstance(texts, str):
                texts = [texts]
            
            if not texts:
                return np.array([])
            
            # Encode texts
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=len(texts) > 100
            )
            
            logger.debug(f"Encoded {len(texts)} texts to {embeddings.shape} embeddings")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to encode texts: {e}")
            raise Exception(f"Text encoding failed: {e}")
    
    def encode_batch(self, texts: List[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """Encode texts in batches for memory efficiency.
        
        Args:
            texts: List of text strings
            batch_size: Size of batches for processing
            normalize: Whether to normalize embeddings
            
        Returns:
            Numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.encode(batch, normalize=normalize)
            all_embeddings.append(batch_embeddings)
            
            logger.debug(f"Processed batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
        
        return np.vstack(all_embeddings)
    
    def similarity(self, text1: str, text2: str, normalize: bool = True) -> float:
        """Calculate cosine similarity between two texts.
        
        Args:
            text1: First text string
            text2: Second text string
            normalize: Whether to normalize embeddings
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        try:
            embeddings = self.encode([text1, text2], normalize=normalize)
            
            if normalize:
                # For normalized embeddings, cosine similarity is just dot product
                similarity = np.dot(embeddings[0], embeddings[1])
            else:
                # Calculate cosine similarity manually
                dot_product = np.dot(embeddings[0], embeddings[1])
                norm1 = np.linalg.norm(embeddings[0])
                norm2 = np.linalg.norm(embeddings[1])
                similarity = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Failed to calculate similarity: {e}")
            raise Exception(f"Similarity calculation failed: {e}")
    
    def batch_similarity(self, query_text: str, candidate_texts: List[str], normalize: bool = True) -> List[float]:
        """Calculate similarities between query and multiple candidate texts.
        
        Args:
            query_text: Query text string
            candidate_texts: List of candidate text strings
            normalize: Whether to normalize embeddings
            
        Returns:
            List of similarity scores
        """
        try:
            all_texts = [query_text] + candidate_texts
            embeddings = self.encode(all_texts, normalize=normalize)
            
            query_embedding = embeddings[0]
            candidate_embeddings = embeddings[1:]
            
            if normalize:
                # For normalized embeddings, cosine similarity is just dot product
                similarities = np.dot(candidate_embeddings, query_embedding)
            else:
                # Calculate cosine similarities manually
                similarities = []
                for candidate_embedding in candidate_embeddings:
                    dot_product = np.dot(query_embedding, candidate_embedding)
                    norm1 = np.linalg.norm(query_embedding)
                    norm2 = np.linalg.norm(candidate_embedding)
                    similarity = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
                    similarities.append(similarity)
                similarities = np.array(similarities)
            
            return similarities.tolist()
            
        except Exception as e:
            logger.error(f"Failed to calculate batch similarities: {e}")
            raise Exception(f"Batch similarity calculation failed: {e}")
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension
        """
        return self.embedding_dim
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "device": str(self.model.device),
            "max_seq_length": self.model.max_seq_length
        }
    
    def change_model(self, model_name: str) -> None:
        """Change to a different sentence transformer model.
        
        Args:
            model_name: Name of the new model to load
        """
        try:
            logger.info(f"Changing model from {self.model_name} to {model_name}")
            
            # Load new model
            new_model = SentenceTransformer(model_name, device=self.device)
            new_embedding_dim = new_model.get_sentence_embedding_dimension()
            
            # Update model and properties
            self.model = new_model
            self.model_name = model_name
            self.embedding_dim = new_embedding_dim
            
            logger.info(f"Model changed successfully. New embedding dimension: {new_embedding_dim}")
            
        except Exception as e:
            logger.error(f"Failed to change model: {e}")
            raise Exception(f"Model change failed: {e}")
