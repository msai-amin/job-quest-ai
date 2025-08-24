"""Hybrid retriever combining dense vector search with BM25."""

import logging
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from rank_bm25 import BM25Okapi

from ..schemas import Snippet
from .index_faiss import FAISSIndex
from .embedder import SentenceTransformerEmbedder

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid retriever combining dense vector search with BM25."""
    
    def __init__(self, faiss_index: FAISSIndex, embedder: SentenceTransformerEmbedder):
        """Initialize the hybrid retriever.
        
        Args:
            faiss_index: FAISS vector index
            embedder: Sentence transformer embedder
        """
        self.faiss_index = faiss_index
        self.embedder = embedder
        self.bm25_index = None
        self._build_bm25_index()
    
    def _build_bm25_index(self) -> None:
        """Build BM25 index from snippets."""
        try:
            if not self.faiss_index.snippets:
                logger.warning("No snippets available for BM25 index")
                return
            
            # Tokenize snippets for BM25
            tokenized_snippets = []
            for snippet in self.faiss_index.snippets:
                # Simple tokenization (split on whitespace and punctuation)
                tokens = self._tokenize_text(snippet.text)
                tokenized_snippets.append(tokens)
            
            # Create BM25 index
            self.bm25_index = BM25Okapi(tokenized_snippets)
            logger.info(f"Built BM25 index with {len(tokenized_snippets)} documents")
            
        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            self.bm25_index = None
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Simple tokenization for BM25.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        import re
        
        # Convert to lowercase and split on whitespace/punctuation
        tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Filter out very short tokens and common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        tokens = [token for token in tokens if len(token) > 2 and token not in stop_words]
        
        return tokens
    
    def retrieve(self, query: str, k: int = 50, dense_weight: float = 0.7, bm25_weight: float = 0.3) -> List[Tuple[Snippet, float]]:
        """Retrieve relevant snippets using hybrid approach.
        
        Args:
            query: Search query
            k: Number of results to return
            dense_weight: Weight for dense vector search scores
            bm25_weight: Weight for BM25 scores
            
        Returns:
            List of (snippet, combined_score) tuples
        """
        try:
            # Get dense search results
            dense_results = self._dense_search(query, k * 2)  # Get more for better combination
            
            # Get BM25 results
            bm25_results = self._bm25_search(query, k * 2)
            
            # Combine results
            combined_results = self._combine_results(
                dense_results, bm25_results, dense_weight, bm25_weight, k
            )
            
            logger.info(f"Hybrid retrieval returned {len(combined_results)} results")
            return combined_results
            
        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            # Fallback to dense search only
            return self._dense_search(query, k)
    
    def _dense_search(self, query: str, k: int) -> List[Tuple[Snippet, float]]:
        """Perform dense vector search.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            # Encode query
            query_embedding = self.embedder.encode(query)
            
            # Search FAISS index
            results = self.faiss_index.search_snippets(query_embedding, k)
            
            return results
            
        except Exception as e:
            logger.error(f"Dense search failed: {e}")
            return []
    
    def _bm25_search(self, query: str, k: int) -> List[Tuple[Snippet, float]]:
        """Perform BM25 search.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            if not self.bm25_index:
                logger.warning("BM25 index not available")
                return []
            
            # Tokenize query
            query_tokens = self._tokenize_text(query)
            
            if not query_tokens:
                return []
            
            # Get BM25 scores
            scores = self.bm25_index.get_scores(query_tokens)
            
            # Get top k results
            top_indices = np.argsort(scores)[::-1][:k]
            
            # Create results
            results = []
            for idx in top_indices:
                if scores[idx] > 0:  # Only include relevant results
                    snippet = self.faiss_index.snippets[idx]
                    # Normalize BM25 score to 0-1 range
                    normalized_score = min(scores[idx] / max(scores), 1.0) if max(scores) > 0 else 0.0
                    results.append((snippet, float(normalized_score)))
            
            return results
            
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return []
    
    def _combine_results(self, dense_results: List[Tuple[Snippet, float]], 
                        bm25_results: List[Tuple[Snippet, float]], 
                        dense_weight: float, bm25_weight: float, k: int) -> List[Tuple[Snippet, float]]:
        """Combine dense and BM25 results using weighted scoring.
        
        Args:
            dense_results: Dense search results
            bm25_results: BM25 search results
            dense_weight: Weight for dense scores
            bm25_weight: Weight for BM25 scores
            k: Number of final results to return
            
        Returns:
            List of (snippet, combined_score) tuples
        """
        try:
            # Create snippet to score mapping
            snippet_scores = {}
            
            # Add dense search scores
            for snippet, score in dense_results:
                snippet_id = snippet.id
                if snippet_id not in snippet_scores:
                    snippet_scores[snippet_id] = {'dense': 0.0, 'bm25': 0.0, 'snippet': snippet}
                snippet_scores[snippet_id]['dense'] = score
            
            # Add BM25 scores
            for snippet, score in bm25_results:
                snippet_id = snippet.id
                if snippet_id not in snippet_scores:
                    snippet_scores[snippet_id] = {'dense': 0.0, 'bm25': 0.0, 'snippet': snippet}
                snippet_scores[snippet_id]['bm25'] = score
            
            # Calculate combined scores
            combined_results = []
            for snippet_id, scores_dict in snippet_scores.items():
                combined_score = (
                    dense_weight * scores_dict['dense'] + 
                    bm25_weight * scores_dict['bm25']
                )
                combined_results.append((scores_dict['snippet'], combined_score))
            
            # Sort by combined score and return top k
            combined_results.sort(key=lambda x: x[1], reverse=True)
            
            return combined_results[:k]
            
        except Exception as e:
            logger.error(f"Failed to combine results: {e}")
            # Return dense results as fallback
            return dense_results[:k]
    
    def retrieve_with_filters(self, query: str, filters: Dict[str, Any], k: int = 50) -> List[Tuple[Snippet, float]]:
        """Retrieve results with additional filters.
        
        Args:
            query: Search query
            filters: Dictionary of filters to apply
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            # Get initial results
            results = self.retrieve(query, k * 2)  # Get more to account for filtering
            
            # Apply filters
            filtered_results = []
            for snippet, score in results:
                if self._apply_filters(snippet, filters):
                    filtered_results.append((snippet, score))
                    if len(filtered_results) >= k:
                        break
            
            logger.info(f"Filtered retrieval returned {len(filtered_results)} results")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Filtered retrieval failed: {e}")
            return self.retrieve(query, k)
    
    def _apply_filters(self, snippet: Snippet, filters: Dict[str, Any]) -> bool:
        """Apply filters to a snippet.
        
        Args:
            snippet: Snippet to filter
            filters: Dictionary of filters
            
        Returns:
            True if snippet passes all filters
        """
        try:
            for filter_key, filter_value in filters.items():
                if filter_key == 'source_type' and snippet.source_type != filter_value:
                    return False
                elif filter_key == 'min_length' and len(snippet.text) < filter_value:
                    return False
                elif filter_key == 'max_length' and len(snippet.text) > filter_value:
                    return False
                elif filter_key == 'source_id' and snippet.source_id != filter_value:
                    return False
                # Add more filters as needed
            
            return True
            
        except Exception as e:
            logger.warning(f"Filter application failed: {e}")
            return True  # Include snippet if filtering fails
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get statistics about the retriever.
        
        Returns:
            Dictionary with retrieval statistics
        """
        try:
            stats = {
                'total_snippets': len(self.faiss_index.snippets),
                'bm25_available': self.bm25_index is not None,
                'embedding_dimension': self.embedder.get_embedding_dimension(),
                'faiss_stats': self.faiss_index.get_index_stats()
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get retrieval stats: {e}")
            return {}
    
    def update_bm25_index(self) -> None:
        """Rebuild BM25 index (useful after adding new snippets)."""
        try:
            self._build_bm25_index()
            logger.info("BM25 index updated")
        except Exception as e:
            logger.error(f"Failed to update BM25 index: {e}")
    
    def search_by_source(self, source_id: str, query: str = "", k: int = 20) -> List[Tuple[Snippet, float]]:
        """Search within a specific source.
        
        Args:
            source_id: Source identifier to search within
            query: Optional search query
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            # Filter snippets by source
            source_snippets = [s for s in self.faiss_index.snippets if s.source_id == source_id]
            
            if not source_snippets:
                return []
            
            if not query:
                # Return snippets without scoring if no query
                return [(s, 1.0) for s in source_snippets[:k]]
            
            # Create temporary FAISS index for source
            temp_index = FAISSIndex(self.embedder.get_embedding_dimension())
            
            # Get embeddings for source snippets
            snippet_texts = [s.text for s in source_snippets]
            embeddings = self.embedder.encode(snippet_texts)
            
            # Add to temporary index
            temp_index.add_snippets(source_snippets, embeddings)
            
            # Search
            query_embedding = self.embedder.encode(query)
            results = temp_index.search_snippets(query_embedding, k)
            
            return results
            
        except Exception as e:
            logger.error(f"Source search failed: {e}")
            return []
