"""HTML document loader using trafilatura and readability."""

import logging
from pathlib import Path
from typing import List, Optional, Union
from urllib.parse import urlparse

import trafilatura
import requests
from bs4 import BeautifulSoup

from .base_loader import BaseLoader
from ..schemas import Snippet

logger = logging.getLogger(__name__)


class HTMLLoader(BaseLoader):
    """HTML document loader with text extraction and chunking."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize HTML loader.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
        """
        super().__init__(chunk_size, chunk_overlap)
    
    def load(self, file_path: Union[Path, str]) -> List[Snippet]:
        """Load and chunk an HTML document.
        
        Args:
            file_path: Path to HTML file or URL string
            
        Returns:
            List of text snippets with metadata
            
        Raises:
            FileNotFoundError: If HTML file doesn't exist
            Exception: If HTML processing fails
        """
        if isinstance(file_path, str):
            # Handle URL input
            return self._load_from_url(file_path)
        else:
            # Handle file input
            return self._load_from_file(file_path)
    
    def _load_from_file(self, file_path: Path) -> List[Snippet]:
        """Load HTML from local file.
        
        Args:
            file_path: Path to HTML file
            
        Returns:
            List of text snippets
        """
        if not file_path.exists():
            raise FileNotFoundError(f"HTML file not found: {file_path}")
        
        if file_path.suffix.lower() not in ['.html', '.htm']:
            raise ValueError(f"File must be HTML: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            return self._process_html(html_content, file_path.stem, "html_file")
            
        except Exception as e:
            logger.error(f"Failed to load HTML file {file_path}: {e}")
            raise Exception(f"HTML file processing failed: {e}")
    
    def _load_from_url(self, url: str) -> List[Snippet]:
        """Load HTML from URL.
        
        Args:
            url: URL to fetch HTML from
            
        Returns:
            List of text snippets
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            html_content = response.text
            source_id = self._extract_domain(url)
            
            return self._process_html(html_content, source_id, "html_url")
            
        except Exception as e:
            logger.error(f"Failed to load HTML from URL {url}: {e}")
            raise Exception(f"HTML URL processing failed: {e}")
    
    def _process_html(self, html_content: str, source_id: str, source_type: str) -> List[Snippet]:
        """Process HTML content and extract text.
        
        Args:
            html_content: Raw HTML content
            source_id: Source identifier
            source_type: Type of source
            
        Returns:
            List of text snippets
        """
        try:
            # Try trafilatura first (better for article extraction)
            extracted_text = trafilatura.extract(html_content, include_formatting=True)
            
            if not extracted_text:
                # Fallback to BeautifulSoup for general HTML
                soup = BeautifulSoup(html_content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Extract text from body
                body = soup.find('body')
                if body:
                    extracted_text = body.get_text()
                else:
                    extracted_text = soup.get_text()
            
            if not extracted_text or len(extracted_text.strip()) < 100:
                logger.warning(f"Extracted text too short from {source_id}")
                return []
            
            # Clean the extracted text
            cleaned_text = self._clean_text(extracted_text)
            
            # Create snippets
            snippets = self._chunk_text(cleaned_text, source_id, source_type)
            
            # Add HTML-specific metadata
            metadata = {
                "source_type": source_type,
                "text_length": len(cleaned_text),
                "snippet_count": len(snippets)
            }
            
            for snippet in snippets:
                snippet.metadata.update(metadata)
            
            logger.info(f"Loaded {len(snippets)} snippets from HTML: {source_id}")
            return snippets
            
        except Exception as e:
            logger.error(f"Failed to process HTML content: {e}")
            raise Exception(f"HTML processing failed: {e}")
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted HTML text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace and normalize
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove lines that are just whitespace or very short
            if line.strip() and len(line.strip()) > 3:
                # Normalize whitespace within line
                cleaned_line = ' '.join(line.split())
                cleaned_lines.append(cleaned_line)
        
        return '\n'.join(cleaned_lines)
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain name from URL.
        
        Args:
            url: URL string
            
        Returns:
            Domain name
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            if domain.startswith('www.'):
                domain = domain[4:]
            return domain
        except Exception:
            return "unknown_domain"
    
    def extract_metadata(self, html_content: str) -> dict:
        """Extract metadata from HTML content.
        
        Args:
            html_content: Raw HTML content
            
        Returns:
            Dictionary of metadata
        """
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            metadata = {}
            
            # Extract title
            title_tag = soup.find('title')
            if title_tag:
                metadata['title'] = title_tag.get_text().strip()
            
            # Extract meta description
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc:
                metadata['description'] = meta_desc.get('content', '').strip()
            
            # Extract meta keywords
            meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
            if meta_keywords:
                metadata['keywords'] = meta_keywords.get('content', '').strip()
            
            # Extract Open Graph tags
            og_tags = soup.find_all('meta', attrs={'property': lambda x: x and x.startswith('og:')})
            for tag in og_tags:
                property_name = tag.get('property', '').replace('og:', '')
                content = tag.get('content', '').strip()
                if content:
                    metadata[f'og_{property_name}'] = content
            
            return metadata
            
        except Exception as e:
            logger.warning(f"Failed to extract HTML metadata: {e}")
            return {}
