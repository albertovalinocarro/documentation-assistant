"""
Document ingestion utilities for processing various document formats.
"""

import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Metadata for ingested documents."""
    source: str
    filename: str
    file_type: str
    size: int
    created_at: str
    page_count: Optional[int] = None


class DocumentIngestion:
    """
    Handles document ingestion from various sources and formats.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        supported_formats: Optional[List[str]] = None
    ):
        """
        Initialize document ingestion.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            supported_formats: List of supported file formats
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.supported_formats = supported_formats or [
            '.txt', '.md', '.pdf', '.docx', '.html', '.rst'
        ]
        
        logger.info(f"Initialized DocumentIngestion with chunk_size: {chunk_size}")
    
    def load_documents(self, path: str) -> List[Dict[str, Any]]:
        """
        Load documents from a given path.
        
        Args:
            path: Path to documents (file or directory)
            
        Returns:
            List of loaded documents with content and metadata
        """
        documents = []
        path_obj = Path(path)
        
        if path_obj.is_file():
            documents.extend(self._load_single_file(path_obj))
        elif path_obj.is_dir():
            documents.extend(self._load_directory(path_obj))
        else:
            logger.error(f"Invalid path: {path}")
            raise ValueError(f"Path does not exist: {path}")
        
        logger.info(f"Loaded {len(documents)} documents from {path}")
        return documents
    
    def _load_single_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load a single file."""
        if file_path.suffix.lower() not in self.supported_formats:
            logger.warning(f"Unsupported format: {file_path.suffix}")
            return []
        
        try:
            content = self._extract_content(file_path)
            chunks = self._split_text(content)
            
            metadata = DocumentMetadata(
                source=str(file_path),
                filename=file_path.name,
                file_type=file_path.suffix,
                size=file_path.stat().st_size,
                created_at=str(file_path.stat().st_ctime)
            )
            
            documents = []
            for i, chunk in enumerate(chunks):
                doc = {
                    "content": chunk,
                    "metadata": {
                        **metadata.__dict__,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    }
                }
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            return []
    
    def _load_directory(self, dir_path: Path) -> List[Dict[str, Any]]:
        """Load all supported files from a directory."""
        documents = []
        
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                documents.extend(self._load_single_file(file_path))
        
        return documents
    
    def _extract_content(self, file_path: Path) -> str:
        """Extract text content from a file based on its format."""
        file_extension = file_path.suffix.lower()
        
        if file_extension in ['.txt', '.md', '.rst']:
            return self._extract_text_content(file_path)
        elif file_extension == '.pdf':
            return self._extract_pdf_content(file_path)
        elif file_extension == '.docx':
            return self._extract_docx_content(file_path)
        elif file_extension == '.html':
            return self._extract_html_content(file_path)
        else:
            logger.warning(f"No specific extractor for {file_extension}, trying text extraction")
            return self._extract_text_content(file_path)
    
    def _extract_text_content(self, file_path: Path) -> str:
        """Extract content from text-based files."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _extract_pdf_content(self, file_path: Path) -> str:
        """Extract content from PDF files."""
        # TODO: Implement PDF extraction using PyPDF2 or similar
        logger.warning("PDF extraction not yet implemented")
        return f"PDF content from {file_path.name} (extraction pending)"
    
    def _extract_docx_content(self, file_path: Path) -> str:
        """Extract content from DOCX files."""
        # TODO: Implement DOCX extraction using python-docx
        logger.warning("DOCX extraction not yet implemented")
        return f"DOCX content from {file_path.name} (extraction pending)"
    
    def _extract_html_content(self, file_path: Path) -> str:
        """Extract content from HTML files."""
        # TODO: Implement HTML extraction using BeautifulSoup
        logger.warning("HTML extraction not yet implemented")
        return f"HTML content from {file_path.name} (extraction pending)"
    
    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # Try to split at a sentence boundary
            chunk = text[start:end]
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            
            split_point = max(last_period, last_newline)
            
            # split_point is relative to the chunk, so compare against chunk length
            if split_point > self.chunk_size // 2:
                end = start + split_point + 1
            
            chunks.append(text[start:end])
            # Always move forward, even if overlap >= the chunk just taken
            start = max(end - self.chunk_overlap, start + 1)
        
        return chunks
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats."""
        return self.supported_formats.copy()
    
    def add_supported_format(self, format_ext: str) -> None:
        """Add a new supported file format."""
        if format_ext not in self.supported_formats:
            self.supported_formats.append(format_ext)
            logger.info(f"Added support for {format_ext} files")