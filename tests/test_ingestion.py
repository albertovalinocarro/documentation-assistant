"""
Tests for document ingestion functionality.
"""

import pytest
import tempfile
import os

from documentation_helper import DocumentIngestion, DocumentMetadata


class TestDocumentIngestion:
    """Test cases for DocumentIngestion class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.ingestion = DocumentIngestion(
            chunk_size=100,  # Small chunks for testing
            chunk_overlap=20
        )
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test DocumentIngestion initialization."""
        assert self.ingestion.chunk_size == 100
        assert self.ingestion.chunk_overlap == 20
        assert len(self.ingestion.supported_formats) > 0
    
    def test_supported_formats(self):
        """Test supported file formats."""
        formats = self.ingestion.get_supported_formats()
        
        assert ".txt" in formats
        assert ".md" in formats
        assert ".pdf" in formats
        assert ".docx" in formats
        assert ".html" in formats
    
    def test_add_supported_format(self):
        """Test adding new supported format."""
        initial_count = len(self.ingestion.supported_formats)
        self.ingestion.add_supported_format(".xyz")
        
        assert len(self.ingestion.supported_formats) == initial_count + 1
        assert ".xyz" in self.ingestion.supported_formats
    
    def test_load_single_text_file(self):
        """Test loading a single text file."""
        # Create test file
        test_file = os.path.join(self.temp_dir, "test.txt")
        content = "This is a test document with some content for testing."
        
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # Load documents
        documents = self.ingestion.load_documents(test_file)
        
        assert len(documents) >= 1
        assert documents[0]["content"] == content
        assert "metadata" in documents[0]
        assert documents[0]["metadata"]["filename"] == "test.txt"
        assert documents[0]["metadata"]["file_type"] == ".txt"
    
    def test_load_directory(self):
        """Test loading documents from directory."""
        # Create test directory and files
        docs_dir = os.path.join(self.temp_dir, "documents")
        os.makedirs(docs_dir)
        
        # Create multiple test files
        for i in range(3):
            test_file = os.path.join(docs_dir, f"test_{i}.txt")
            with open(test_file, 'w', encoding='utf-8') as f:
                f.write(f"Test document {i} content.")
        
        # Load documents
        documents = self.ingestion.load_documents(docs_dir)
        
        assert len(documents) >= 3  # Should have at least one chunk per file
    
    def test_load_nonexistent_path(self):
        """Test loading from nonexistent path."""
        nonexistent_path = os.path.join(self.temp_dir, "nonexistent")
        
        with pytest.raises(ValueError, match="Path does not exist"):
            self.ingestion.load_documents(nonexistent_path)
    
    def test_unsupported_file_format(self):
        """Test handling unsupported file format."""
        # Create file with unsupported extension
        test_file = os.path.join(self.temp_dir, "test.xyz")
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write("Test content")
        
        # Should return empty list for unsupported format
        documents = self.ingestion.load_documents(test_file)
        assert len(documents) == 0
    
    def test_text_splitting(self):
        """Test text splitting functionality."""
        # Create long text that will be split
        long_text = "This is a sentence. " * 20  # Will exceed chunk_size of 100
        
        chunks = self.ingestion._split_text(long_text)
        
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= self.ingestion.chunk_size + self.ingestion.chunk_overlap
    
    def test_markdown_file_loading(self):
        """Test loading markdown files."""
        # Create test markdown file
        test_file = os.path.join(self.temp_dir, "test.md")
        content = """# Test Document

This is a test markdown document.

## Section 1

Some content here.

## Section 2

More content here."""
        
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # Load documents
        documents = self.ingestion.load_documents(test_file)
        
        # chunk_size=100 splits this file, so check the chunks cover it end to end
        assert len(documents) >= 1
        assert content.startswith(documents[0]["content"])
        assert documents[-1]["content"].endswith("More content here.")
        assert all(doc["metadata"]["file_type"] == ".md" for doc in documents)


class TestDocumentMetadata:
    """Test cases for DocumentMetadata class."""
    
    def test_metadata_creation(self):
        """Test DocumentMetadata creation."""
        metadata = DocumentMetadata(
            source="/path/to/file.txt",
            filename="file.txt",
            file_type=".txt",
            size=1024,
            created_at="2023-01-01T00:00:00"
        )
        
        assert metadata.source == "/path/to/file.txt"
        assert metadata.filename == "file.txt"
        assert metadata.file_type == ".txt"
        assert metadata.size == 1024
        assert metadata.created_at == "2023-01-01T00:00:00"
        assert metadata.page_count is None
    
    def test_metadata_with_page_count(self):
        """Test DocumentMetadata with page count."""
        metadata = DocumentMetadata(
            source="/path/to/file.pdf",
            filename="file.pdf",
            file_type=".pdf",
            size=2048,
            created_at="2023-01-01T00:00:00",
            page_count=10
        )
        
        assert metadata.page_count == 10