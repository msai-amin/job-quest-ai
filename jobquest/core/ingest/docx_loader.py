"""DOCX document loader using python-docx."""

import logging
from pathlib import Path
from typing import List, Dict, Any

from docx import Document
from docx.document import Document as DocumentType
from docx.table import Table
from docx.text.paragraph import Paragraph

from .base_loader import BaseLoader
from ..schemas import Snippet

logger = logging.getLogger(__name__)


class DOCXLoader(BaseLoader):
    """DOCX document loader with text extraction and chunking."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize DOCX loader.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
        """
        super().__init__(chunk_size, chunk_overlap)
    
    def load(self, file_path: Path) -> List[Snippet]:
        """Load and chunk a DOCX document.
        
        Args:
            file_path: Path to the DOCX file
            
        Returns:
            List of text snippets with metadata
            
        Raises:
            FileNotFoundError: If DOCX file doesn't exist
            Exception: If DOCX processing fails
        """
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {file_path}")
        
        if file_path.suffix.lower() != '.docx':
            raise ValueError(f"File must be a DOCX: {file_path}")
        
        try:
            doc = Document(file_path)
            text_content = self._extract_text_from_docx(doc)
            metadata = self._extract_metadata(file_path)
            metadata.update(self._extract_docx_metadata(doc))
            
            source_id = file_path.stem
            snippets = self._chunk_text(text_content, source_id, "docx")
            
            # Add DOCX-specific metadata to snippets
            for snippet in snippets:
                snippet.metadata.update(metadata)
            
            logger.info(f"Loaded {len(snippets)} snippets from DOCX: {file_path}")
            return snippets
            
        except Exception as e:
            logger.error(f"Failed to load DOCX {file_path}: {e}")
            raise Exception(f"DOCX processing failed: {e}")
    
    def _extract_text_from_docx(self, doc: DocumentType) -> str:
        """Extract text content from DOCX document.
        
        Args:
            doc: python-docx Document object
            
        Returns:
            Concatenated text from all elements
        """
        text_parts = []
        
        # Extract text from paragraphs
        for paragraph in doc.paragraphs:
            text = self._extract_paragraph_text(paragraph)
            if text.strip():
                text_parts.append(text)
        
        # Extract text from tables
        for table in doc.tables:
            table_text = self._extract_table_text(table)
            if table_text.strip():
                text_parts.append(table_text)
        
        # Extract text from headers and footers
        for section in doc.sections:
            header = section.header
            footer = section.footer
            
            for paragraph in header.paragraphs:
                text = self._extract_paragraph_text(paragraph)
                if text.strip():
                    text_parts.append(f"[Header] {text}")
            
            for paragraph in footer.paragraphs:
                text = self._extract_paragraph_text(paragraph)
                if text.strip():
                    text_parts.append(f"[Footer] {text}")
        
        return "\n\n".join(text_parts)
    
    def _extract_paragraph_text(self, paragraph: Paragraph) -> str:
        """Extract text from a paragraph with formatting awareness.
        
        Args:
            paragraph: DOCX paragraph object
            
        Returns:
            Formatted text string
        """
        text_parts = []
        
        for run in paragraph.runs:
            run_text = run.text.strip()
            if run_text:
                # Apply basic formatting markers
                if run.bold:
                    run_text = f"**{run_text}**"
                if run.italic:
                    run_text = f"*{run_text}*"
                if run.underline:
                    run_text = f"__{run_text}__"
                
                text_parts.append(run_text)
        
        return " ".join(text_parts)
    
    def _extract_table_text(self, table: Table) -> str:
        """Extract text from a table.
        
        Args:
            table: DOCX table object
            
        Returns:
            Formatted table text
        """
        table_texts = []
        
        for row in table.rows:
            row_texts = []
            for cell in row.cells:
                cell_text = ""
                for paragraph in cell.paragraphs:
                    cell_text += self._extract_paragraph_text(paragraph) + " "
                row_texts.append(cell_text.strip())
            
            if any(row_texts):
                table_texts.append(" | ".join(row_texts))
        
        return "\n".join(table_texts)
    
    def _extract_docx_metadata(self, doc: DocumentType) -> Dict[str, Any]:
        """Extract metadata from DOCX document.
        
        Args:
            doc: python-docx Document object
            
        Returns:
            Dictionary of document metadata
        """
        metadata = {}
        
        # Extract core properties
        core_props = doc.core_properties
        if core_props.title:
            metadata['title'] = core_props.title
        if core_props.author:
            metadata['author'] = core_props.author
        if core_props.subject:
            metadata['subject'] = core_props.subject
        if core_props.keywords:
            metadata['keywords'] = core_props.keywords
        if core_props.comments:
            metadata['comments'] = core_props.comments
        if core_props.category:
            metadata['category'] = core_props.category
        
        # Extract dates
        if core_props.created:
            metadata['created_date'] = core_props.created.isoformat()
        if core_props.modified:
            metadata['modified_date'] = core_props.modified.isoformat()
        if core_props.last_modified_by:
            metadata['last_modified_by'] = core_props.last_modified_by
        
        # Extract document statistics
        metadata['paragraph_count'] = len(doc.paragraphs)
        metadata['table_count'] = len(doc.tables)
        metadata['section_count'] = len(doc.sections)
        
        # Extract styles information
        styles_used = set()
        for paragraph in doc.paragraphs:
            if paragraph.style:
                styles_used.add(paragraph.style.name)
        metadata['styles_used'] = list(styles_used)
        
        return metadata
    
    def extract_structure(self, file_path: Path) -> Dict[str, Any]:
        """Extract document structure information.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            Dictionary with document structure
        """
        try:
            doc = Document(file_path)
            
            structure = {
                'paragraphs': [],
                'tables': [],
                'sections': []
            }
            
            # Analyze paragraphs
            for i, paragraph in enumerate(doc.paragraphs):
                if paragraph.text.strip():
                    structure['paragraphs'].append({
                        'index': i,
                        'text': paragraph.text[:100] + '...' if len(paragraph.text) > 100 else paragraph.text,
                        'style': paragraph.style.name if paragraph.style else 'Normal',
                        'alignment': str(paragraph.alignment) if paragraph.alignment else 'left'
                    })
            
            # Analyze tables
            for i, table in enumerate(doc.tables):
                structure['tables'].append({
                    'index': i,
                    'rows': len(table.rows),
                    'columns': len(table.columns) if table.rows else 0
                })
            
            # Analyze sections
            for i, section in enumerate(doc.sections):
                structure['sections'].append({
                    'index': i,
                    'page_width': section.page_width.inches,
                    'page_height': section.page_height.inches,
                    'left_margin': section.left_margin.inches,
                    'right_margin': section.right_margin.inches
                })
            
            return structure
            
        except Exception as e:
            logger.error(f"Failed to extract structure from DOCX {file_path}: {e}")
            return {}
