"""Cross-encoder reranker for improving retrieval quality."""

import logging
from typing import List, Tuple, Optional
import numpy as np

from ..schemas import Snippet

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Cross-encoder reranker for improving retrieval quality."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: Optional[str] = None):
        """Initialize the cross-encoder reranker.
        
        Args:
            model_name: Name of the cross-encoder model
            device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder model: {model_name}")
            self.model = CrossEncoder(model_name, device=device)
            logger.info("Cross-encoder model loaded successfully")
        except ImportError:
            logger.warning("sentence-transformers not available, cross-encoder disabled")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {e}")
            self.model = None
    
    def rerank(self, query: str, snippets: List[Snippet], top_k: int = 12) -> List[Tuple[Snippet, float]]:
        """Rerank snippets using cross-encoder.
        
        Args:
            query: Search query
            snippets: List of snippets to rerank
            top_k: Number of top results to return
            
        Returns:
            List of (snippet, score) tuples, sorted by score
        """
        if not self.model or not snippets:
            # Return original snippets if no model or no snippets
            return [(snippet, 1.0) for snippet in snippets[:top_k]]
        
        try:
            # Prepare pairs for cross-encoder
            pairs = [(query, snippet.text) for snippet in snippets]
            
            # Get cross-encoder scores
            scores = self.model.predict(pairs)
            
            # Create (snippet, score) pairs
            scored_snippets = list(zip(snippets, scores))
            
            # Sort by score (higher is better for cross-encoder)
            scored_snippets.sort(key=lambda x: x[1], reverse=True)
            
            # Return top k results
            return scored_snippets[:top_k]
            
        except Exception as e:
            logger.error(f"Cross-encoder reranking failed: {e}")
            # Return original snippets as fallback
            return [(snippet, 1.0) for snippet in snippets[:top_k]]
    
    def rerank_with_metadata(self, query: str, snippets: List[Snippet], top_k: int = 12) -> List[Tuple[Snippet, float, dict]]:
        """Rerank snippets and include metadata about the reranking.
        
        Args:
            query: Search query
            snippets: List of snippets to rerank
            top_k: Number of top results to return
            
        Returns:
            List of (snippet, score, metadata) tuples
        """
        try:
            # Perform basic reranking
            reranked_results = self.rerank(query, snippets, top_k)
            
            # Add metadata
            results_with_metadata = []
            for i, (snippet, score) in enumerate(reranked_results):
                metadata = {
                    'rerank_position': i + 1,
                    'original_position': snippets.index(snippet) + 1,
                    'rerank_score': float(score),
                    'rerank_model': self.model_name,
                    'query_length': len(query),
                    'snippet_length': len(snippet.text)
                }
                results_with_metadata.append((snippet, score, metadata))
            
            return results_with_metadata
            
        except Exception as e:
            logger.error(f"Reranking with metadata failed: {e}")
            # Return basic results as fallback
            return [(snippet, 1.0, {}) for snippet in snippets[:top_k]]
    
    def batch_rerank(self, queries: List[str], snippets_list: List[List[Snippet]], top_k: int = 12) -> List[List[Tuple[Snippet, float]]]:
        """Rerank multiple query-snippet sets in batch.
        
        Args:
            queries: List of search queries
            snippets_list: List of snippet lists (one per query)
            top_k: Number of top results to return per query
            
        Returns:
            List of reranked results per query
        """
        if not self.model:
            # Return original snippets if no model
            return [[(snippet, 1.0) for snippet in snippets[:top_k]] for snippets in snippets_list]
        
        try:
            all_results = []
            
            for query, snippets in zip(queries, snippets_list):
                if not snippets:
                    all_results.append([])
                    continue
                
                # Rerank this query's snippets
                reranked = self.rerank(query, snippets, top_k)
                all_results.append(reranked)
            
            return all_results
            
        except Exception as e:
            logger.error(f"Batch reranking failed: {e}")
            # Return original snippets as fallback
            return [[(snippet, 1.0) for snippet in snippets[:top_k]] for snippets in snippets_list]
    
    def get_reranking_stats(self, query: str, original_snippets: List[Snippet], reranked_snippets: List[Tuple[Snippet, float]]) -> dict:
        """Get statistics about the reranking process.
        
        Args:
            query: Original search query
            original_snippets: Original snippet list
            reranked_snippets: Reranked results
            
        Returns:
            Dictionary with reranking statistics
        """
        try:
            if not reranked_snippets:
                return {}
            
            # Calculate position changes
            position_changes = []
            for snippet, score in reranked_snippets:
                original_pos = original_snippets.index(snippet) + 1
                rerank_pos = reranked_snippets.index((snippet, score)) + 1
                position_changes.append(original_pos - rerank_pos)
            
            # Calculate score statistics
            scores = [score for _, score in reranked_snippets]
            
            stats = {
                'query_length': len(query),
                'total_snippets': len(original_snippets),
                'reranked_count': len(reranked_snippets),
                'score_mean': float(np.mean(scores)),
                'score_std': float(np.std(scores)),
                'score_min': float(np.min(scores)),
                'score_max': float(np.max(scores)),
                'position_changes': position_changes,
                'avg_position_change': float(np.mean(position_changes)),
                'model_used': self.model_name if self.model else 'none'
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get reranking stats: {e}")
            return {}
    
    def is_available(self) -> bool:
        """Check if cross-encoder is available.
        
        Returns:
            True if cross-encoder is loaded and ready
        """
        return self.model is not None
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if not self.model:
            return {'available': False, 'model_name': self.model_name}
        
        try:
            return {
                'available': True,
                'model_name': self.model_name,
                'device': str(self.model.device),
                'max_length': getattr(self.model, 'max_length', 'unknown')
            }
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            return {'available': False, 'model_name': self.model_name, 'error': str(e)}
    
    def change_model(self, model_name: str) -> None:
        """Change to a different cross-encoder model.
        
        Args:
            model_name: Name of the new model to load
        """
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"Changing cross-encoder model from {self.model_name} to {model_name}")
            
            # Load new model
            new_model = CrossEncoder(model_name, device=self.device)
            
            # Update model and properties
            self.model = new_model
            self.model_name = model_name
            
            logger.info(f"Cross-encoder model changed successfully")
            
        except Exception as e:
            logger.error(f"Failed to change cross-encoder model: {e}")
            raise Exception(f"Model change failed: {e}")
    
    def optimize_for_query(self, query: str) -> None:
        """Optimize the model for a specific query type (placeholder for future enhancements).
        
        Args:
            query: Query to optimize for
        """
        # TODO: Implement query-specific optimizations
        # This could include dynamic model selection, query preprocessing, etc.
        logger.debug(f"Query optimization requested for: {query[:50]}...")
        pass
