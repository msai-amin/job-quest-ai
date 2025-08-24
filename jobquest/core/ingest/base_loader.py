"""Base loader for document ingestion."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pathlib import Path

from ..schemas import Snippet


class BaseLoader(ABC):
    """Abstract base class for document loaders."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize the loader.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    @abstractmethod
    def load(self, file_path: Path) -> List[Snippet]:
        """Load and chunk a document into snippets.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of text snippets with metadata
        """
        pass
    
    def _chunk_text(self, text: str, source_id: str, source_type: str) -> List[Snippet]:
        """Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            source_id: Source document identifier
            source_type: Type of source document
            
        Returns:
            List of text snippets
        """
        if len(text) <= self.chunk_size:
            return [Snippet(
                id=f"{source_id}_chunk_0",
                text=text.strip(),
                source_id=source_id,
                source_type=source_type,
                start_char=0,
                end_char=len(text)
            )]
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            # Try to break at sentence boundaries
            if end < len(text):
                # Look for sentence endings
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in '.!?':
                        end = i + 1
                        break
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Snippet(
                    id=f"{source_id}_chunk_{chunk_id}",
                    text=chunk_text,
                    source_id=source_id,
                    source_type=source_type,
                    start_char=start,
                    end_char=end
                ))
                chunk_id += 1
            
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def _extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract basic metadata from file path.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary of metadata
        """
        return {
            "filename": file_path.name,
            "file_extension": file_path.suffix.lower(),
            "file_size": file_path.stat().st_size if file_path.exists() else 0,
            "last_modified": file_path.stat().st_mtime if file_path.exists() else None
        }
