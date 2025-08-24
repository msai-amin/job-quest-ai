"""Main RAG pipeline orchestrating all components."""

import logging
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path

from ..schemas import Snippet, ResumeProfile, JobPosting
from .embedder import SentenceTransformerEmbedder
from .index_faiss import FAISSIndex
from .retriever import HybridRetriever
from .reranker import CrossEncoderReranker
from .prompts import PromptManager

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG pipeline orchestrating retrieval and generation."""
    
    def __init__(self, 
                 embedder: Optional[SentenceTransformerEmbedder] = None,
                 index_path: Optional[Path] = None,
                 device: Optional[str] = None):
        """Initialize the RAG pipeline.
        
        Args:
            embedder: Pre-configured embedder (optional)
            index_path: Path to load existing index (optional)
            device: Device to use for models
        """
        # Initialize components
        self.embedder = embedder or SentenceTransformerEmbedder(device=device)
        self.faiss_index = FAISSIndex(
            dimension=self.embedder.get_embedding_dimension(),
            index_type="hnsw"  # Good balance of speed/accuracy
        )
        self.retriever = HybridRetriever(self.faiss_index, self.embedder)
        self.reranker = CrossEncoderReranker(device=device)
        self.prompt_manager = PromptManager()
        
        # Load existing index if provided
        if index_path and index_path.exists():
            self.load_index(index_path)
        
        logger.info("RAG pipeline initialized successfully")
    
    def add_documents(self, documents: List[Snippet], batch_size: int = 32) -> None:
        """Add documents to the index.
        
        Args:
            documents: List of document snippets
            batch_size: Batch size for embedding generation
        """
        try:
            if not documents:
                logger.warning("No documents provided to add")
                return
            
            logger.info(f"Adding {len(documents)} documents to index")
            
            # Generate embeddings in batches
            document_texts = [doc.text for doc in documents]
            embeddings = self.embedder.encode_batch(document_texts, batch_size=batch_size)
            
            # Add to FAISS index
            self.faiss_index.add_snippets(documents, embeddings)
            
            # Update BM25 index
            self.retriever.update_bm25_index()
            
            logger.info(f"Successfully added {len(documents)} documents to index")
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise Exception(f"Document addition failed: {e}")
    
    def search(self, query: str, k: int = 50, use_reranker: bool = True) -> List[Tuple[Snippet, float]]:
        """Search for relevant documents.
        
        Args:
            query: Search query
            k: Number of results to return
            use_reranker: Whether to use cross-encoder reranking
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            # Initial retrieval
            initial_results = self.retriever.retrieve(query, k=k)
            
            if not initial_results:
                logger.warning(f"No results found for query: {query}")
                return []
            
            if not use_reranker or not self.reranker.is_available():
                logger.info(f"Returning {len(initial_results)} results without reranking")
                return initial_results
            
            # Rerank top results
            top_k_for_rerank = min(20, len(initial_results))  # Rerank top 20
            snippets_to_rerank = [snippet for snippet, _ in initial_results[:top_k_for_rerank]]
            
            logger.info(f"Reranking top {len(snippets_to_rerank)} results")
            reranked_results = self.reranker.rerank(query, snippets_to_rerank, top_k=k)
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise Exception(f"Search failed: {e}")
    
    def search_with_filters(self, query: str, filters: Dict[str, Any], k: int = 50) -> List[Tuple[Snippet, float]]:
        """Search with additional filters.
        
        Args:
            query: Search query
            filters: Dictionary of filters to apply
            k: Number of results to return
            
        Returns:
            List of (snippet, score) tuples
        """
        try:
            results = self.retriever.retrieve_with_filters(query, filters, k=k)
            logger.info(f"Filtered search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Filtered search failed: {e}")
            raise Exception(f"Filtered search failed: {e}")
    
    def generate_job_match(self, resume: ResumeProfile, job: JobPosting, 
                          query: Optional[str] = None) -> Dict[str, Any]:
        """Generate job matching analysis.
        
        Args:
            resume: User resume/profile
            job: Job posting to match against
            query: Optional search query (defaults to job title + requirements)
            
        Returns:
            Dictionary with matching analysis
        """
        try:
            # Create search query if not provided
            if not query:
                query = f"{job.title} {' '.join(job.requirements[:5])}"
            
            # Search for relevant snippets
            search_results = self.search(query, k=20)
            
            if not search_results:
                logger.warning("No relevant snippets found for job matching")
                return {"error": "No relevant content found for analysis"}
            
            # Format snippets for prompt
            job_snippets = self._format_snippets_for_prompt(search_results)
            
            # Prepare prompt variables
            prompt_vars = {
                'resume_summary': resume.summary,
                'core_skills': ', '.join(resume.skills.core),
                'framework_skills': ', '.join(resume.skills.frameworks),
                'cloud_skills': ', '.join(resume.skills.cloud),
                'cloud_tools': ', '.join(resume.skills.tools),
                'job_snippets': job_snippets
            }
            
            # Get formatted prompt
            prompt = self.prompt_manager.format_prompt('job_matching', **prompt_vars)
            
            # TODO: Call LLM here
            # For now, return prompt structure
            return {
                'prompt': prompt,
                'search_results': len(search_results),
                'snippet_count': len(search_results),
                'query_used': query
            }
            
        except Exception as e:
            logger.error(f"Job matching generation failed: {e}")
            raise Exception(f"Job matching failed: {e}")
    
    def generate_cover_letter(self, resume: ResumeProfile, job: JobPosting) -> Dict[str, Any]:
        """Generate cover letter for a job.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Dictionary with cover letter
        """
        try:
            # Search for job-specific content
            query = f"{job.title} {job.company} {' '.join(job.requirements[:3])}"
            search_results = self.search(query, k=15)
            
            if not search_results:
                logger.warning("No relevant snippets found for cover letter")
                return {"error": "No relevant content found for cover letter generation"}
            
            # Format snippets for prompt
            job_snippets = self._format_snippets_for_prompt(search_results)
            
            # Prepare prompt variables
            prompt_vars = {
                'job_title': job.title,
                'company': job.company,
                'job_snippets': job_snippets,
                'resume_summary': resume.summary,
                'seniority_level': job.seniority.value
            }
            
            # Get formatted prompt
            prompt = self.prompt_manager.format_prompt('cover_letter', **prompt_vars)
            
            # TODO: Call LLM here
            return {
                'prompt': prompt,
                'search_results': len(search_results),
                'snippet_count': len(search_results),
                'query_used': query
            }
            
        except Exception as e:
            logger.error(f"Cover letter generation failed: {e}")
            raise Exception(f"Cover letter generation failed: {e}")
    
    def generate_interview_prep(self, resume: ResumeProfile, job: JobPosting) -> Dict[str, Any]:
        """Generate interview preparation materials.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Dictionary with interview prep materials
        """
        try:
            # Search for job requirements and responsibilities
            query = f"{job.title} requirements responsibilities {' '.join(job.requirements)}"
            search_results = self.search(query, k=20)
            
            if not search_results:
                logger.warning("No relevant snippets found for interview prep")
                return {"error": "No relevant content found for interview preparation"}
            
            # Format snippets for prompt
            job_snippets = self._format_snippets_for_prompt(search_results)
            
            # Prepare prompt variables
            prompt_vars = {
                'job_title': job.title,
                'company': job.company,
                'job_requirements': job_snippets,
                'resume_summary': resume.summary
            }
            
            # Get formatted prompt
            prompt = self.prompt_manager.format_prompt('interview_prep', **prompt_vars)
            
            # TODO: Call LLM here
            return {
                'prompt': prompt,
                'search_results': len(search_results),
                'snippet_count': len(search_results),
                'query_used': query
            }
            
        except Exception as e:
            logger.error(f"Interview prep generation failed: {e}")
            raise Exception(f"Interview prep generation failed: {e}")
    
    def generate_skill_gap_analysis(self, resume: ResumeProfile, job: JobPosting) -> Dict[str, Any]:
        """Generate skill gap analysis.
        
        Args:
            resume: User resume/profile
            job: Job posting
            
        Returns:
            Dictionary with skill gap analysis
        """
        try:
            # Search for job requirements and skills
            query = f"{job.title} skills requirements {' '.join(job.requirements)}"
            search_results = self.search(query, k=25)
            
            if not search_results:
                logger.warning("No relevant snippets found for skill gap analysis")
                return {"error": "No relevant content found for skill gap analysis"}
            
            # Format snippets for prompt
            job_snippets = self._format_snippets_for_prompt(search_results)
            
            # Prepare prompt variables
            prompt_vars = {
                'job_requirements': job_snippets,
                'resume_skills': f"Core: {', '.join(resume.skills.core)}\nFrameworks: {', '.join(resume.skills.frameworks)}\nCloud: {', '.join(resume.skills.cloud)}\nTools: {', '.join(resume.skills.tools)}"
            }
            
            # Get formatted prompt
            prompt = self.prompt_manager.format_prompt('skill_gap_analysis', **prompt_vars)
            
            # TODO: Call LLM here
            return {
                'prompt': prompt,
                'search_results': len(search_results),
                'snippet_count': len(search_results),
                'query_used': query
            }
            
        except Exception as e:
            logger.error(f"Skill gap analysis generation failed: {e}")
            raise Exception(f"Skill gap analysis failed: {e}")
    
    def _format_snippets_for_prompt(self, search_results: List[Tuple[Snippet, float]]) -> str:
        """Format search results for prompt inclusion.
        
        Args:
            search_results: List of (snippet, score) tuples
            
        Returns:
            Formatted string for prompt
        """
        formatted_snippets = []
        
        for i, (snippet, score) in enumerate(search_results):
            formatted_snippet = f"[{snippet.id}] (Score: {score:.3f})\n{snippet.text[:300]}..."
            formatted_snippets.append(formatted_snippet)
        
        return "\n\n".join(formatted_snippets)
    
    def save_index(self, filepath: Path) -> None:
        """Save the current index to disk.
        
        Args:
            filepath: Path to save the index
        """
        try:
            self.faiss_index.save(filepath)
            logger.info(f"Index saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
            raise Exception(f"Index save failed: {e}")
    
    def load_index(self, filepath: Path) -> None:
        """Load an index from disk.
        
        Args:
            filepath: Path to load the index from
        """
        try:
            self.faiss_index.load(filepath)
            self.retriever.update_bm25_index()
            logger.info(f"Index loaded from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            raise Exception(f"Index load failed: {e}")
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get statistics about the pipeline.
        
        Returns:
            Dictionary with pipeline statistics
        """
        try:
            stats = {
                'embedder': self.embedder.get_model_info(),
                'faiss_index': self.faiss_index.get_index_stats(),
                'retriever': self.retriever.get_retrieval_stats(),
                'reranker': self.reranker.get_model_info(),
                'prompts': {
                    'available_templates': self.prompt_manager.list_templates(),
                    'template_count': len(self.prompt_manager.list_templates())
                }
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get pipeline stats: {e}")
            return {'error': str(e)}
    
    def clear_index(self) -> None:
        """Clear all data from the index."""
        try:
            self.faiss_index.clear()
            self.retriever.update_bm25_index()
            logger.info("Index cleared")
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            raise Exception(f"Index clear failed: {e}")
    
    def update_models(self, embedder_model: Optional[str] = None, 
                     reranker_model: Optional[str] = None) -> None:
        """Update models used by the pipeline.
        
        Args:
            embedder_model: New embedder model name
            reranker_model: New reranker model name
        """
        try:
            if embedder_model:
                self.embedder.change_model(embedder_model)
                logger.info(f"Embedder model updated to {embedder_model}")
            
            if reranker_model:
                self.reranker.change_model(reranker_model)
                logger.info(f"Reranker model updated to {reranker_model}")
                
        except Exception as e:
            logger.error(f"Model update failed: {e}")
            raise Exception(f"Model update failed: {e}")
