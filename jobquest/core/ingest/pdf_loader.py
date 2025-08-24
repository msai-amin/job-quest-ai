"""PDF document loader using pdfplumber."""

import logging
from pathlib import Path
from typing import List, Optional

import pdfplumber

from .base_loader import BaseLoader
from ..schemas import Snippet

logger = logging.getLogger(__name__)


class PDFLoader(BaseLoader):
    """PDF document loader with text extraction and chunking."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize PDF loader.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
        """
        super().__init__(chunk_size, chunk_overlap)
    
    def load(self, file_path: Path) -> List[Snippet]:
        """Load and chunk a PDF document.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of text snippets with metadata
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF processing fails
        """
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if file_path.suffix.lower() != '.pdf':
            raise ValueError(f"File must be a PDF: {file_path}")
        
        try:
            with pdfplumber.open(file_path) as pdf:
                text_content = self._extract_text_from_pdf(pdf)
                metadata = self._extract_metadata(file_path)
                metadata.update({
                    "page_count": len(pdf.pages),
                    "pdf_version": pdf.metadata.get('PDFVersion', 'Unknown'),
                    "creator": pdf.metadata.get('Creator', 'Unknown'),
                    "producer": pdf.metadata.get('Producer', 'Unknown')
                })
                
                source_id = file_path.stem
                snippets = self._chunk_text(text_content, source_id, "pdf")
                
                # Add PDF-specific metadata to snippets
                for snippet in snippets:
                    snippet.metadata.update(metadata)
                
                logger.info(f"Loaded {len(snippets)} snippets from PDF: {file_path}")
                return snippets
                
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise Exception(f"PDF processing failed: {e}")
    
    def _extract_text_from_pdf(self, pdf) -> str:
        """Extract text content from PDF pages.
        
        Args:
            pdf: pdfplumber PDF object
            
        Returns:
            Concatenated text from all pages
        """
        text_parts = []
        
        for page_num, page in enumerate(pdf.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    # Clean up the text
                    cleaned_text = self._clean_text(page_text)
                    if cleaned_text.strip():
                        text_parts.append(cleaned_text)
                        
            except Exception as e:
                logger.warning(f"Failed to extract text from page {page_num}: {e}")
                continue
        
        return "\n\n".join(text_parts)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove lines that are just whitespace or very short
            if line.strip() and len(line.strip()) > 2:
                # Normalize whitespace within line
                cleaned_line = ' '.join(line.split())
                cleaned_lines.append(cleaned_line)
        
        return '\n'.join(cleaned_lines)
    
    def extract_tables(self, file_path: Path) -> List[List[List[str]]]:
        """Extract tables from PDF (for future use).
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of tables, each table is a list of rows
        """
        # TODO: Implement table extraction for structured data
        # This could be useful for parsing job posting tables
        pass
