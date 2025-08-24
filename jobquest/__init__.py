"""JobQuest AI - RAG-powered job matching & career collateral generator."""

__version__ = "0.1.0"
__author__ = "JobQuest AI Team"

from .core.schemas import JobPosting, ResumeProfile, MatchResult
from .core.rag.pipeline import RAGPipeline
from .core.matching.scoring import JobMatcher

__all__ = [
    "JobPosting",
    "ResumeProfile", 
    "MatchResult",
    "RAGPipeline",
    "JobMatcher",
]
