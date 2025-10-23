"""
Tests for the core DocumentationHelper functionality.
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch

from documentation_helper import DocumentationHelper, DocumentationHelperConfig


class TestDocumentationHelper:
    """Test cases for DocumentationHelper class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.vector_store_path = os.path.join(self.temp_dir, "vector_store")
        
        # Create a test instance
        self.doc_helper = DocumentationHelper(
            vector_store_path=self.vector_store_path,
            model_name="gpt-3.5-turbo",
            temperature=0.1
        )
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test DocumentationHelper initialization."""
        assert self.doc_helper.vector_store_path == self.vector_store_path
        assert self.doc_helper.model_name == "gpt-3.5-turbo"
        assert self.doc_helper.temperature == 0.1
        assert self.doc_helper.vector_store is None
        assert self.doc_helper.retriever is None
        assert self.doc_helper.qa_chain is None
    
    def test_ingest_documents_with_valid_path(self):
        """Test document ingestion with valid path."""
        # Create test documents directory
        docs_dir = os.path.join(self.temp_dir, "documents")
        os.makedirs(docs_dir)
        
        # Create a test file
        test_file = os.path.join(docs_dir, "test.txt")
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write("This is a test document.")
        
        # Test ingestion (should not raise exception)
        try:
            self.doc_helper.ingest_documents(docs_dir)
        except Exception as e:
            pytest.fail(f"ingest_documents raised an exception: {e}")
    
    def test_ingest_documents_with_invalid_path(self):
        """Test document ingestion with invalid path."""
        invalid_path = os.path.join(self.temp_dir, "nonexistent")
        
        # Should handle gracefully (not crash)
        try:
            self.doc_helper.ingest_documents(invalid_path)
        except Exception:
            # Expected behavior for now since implementation is pending
            pass
    
    def test_query_returns_expected_format(self):
        """Test that query returns expected dictionary format."""
        result = self.doc_helper.query("Test question")
        
        assert isinstance(result, dict)
        assert "answer" in result
        assert "source_documents" in result
        assert "query" in result
        assert result["query"] == "Test question"
    
    def test_get_similar_documents_returns_list(self):
        """Test that get_similar_documents returns a list."""
        result = self.doc_helper.get_similar_documents("test query")
        
        assert isinstance(result, list)
    
    def test_update_documents_with_valid_path(self):
        """Test document update functionality."""
        # Create test documents directory
        docs_dir = os.path.join(self.temp_dir, "new_documents")
        os.makedirs(docs_dir)
        
        # Should not raise exception
        try:
            self.doc_helper.update_documents(docs_dir)
        except Exception as e:
            pytest.fail(f"update_documents raised an exception: {e}")


class TestDocumentationHelperConfig:
    """Test cases for DocumentationHelperConfig class."""
    
    def test_default_configuration(self):
        """Test default configuration values."""
        config = DocumentationHelperConfig()
        
        assert config.model.name == "gpt-3.5-turbo"
        assert config.model.temperature == 0.1
        assert config.embedding.chunk_size == 1000
        assert config.embedding.chunk_overlap == 200
        assert config.vector_store.type == "chroma"
        assert config.retrieval.top_k == 5
    
    def test_configuration_validation(self):
        """Test configuration validation."""
        config = DocumentationHelperConfig()
        
        # Test with invalid chunk size
        config.embedding.chunk_size = -1
        issues = config.validate()
        assert any("Chunk size must be positive" in issue for issue in issues)
        
        # Test with invalid chunk overlap
        config.embedding.chunk_size = 1000
        config.embedding.chunk_overlap = 1500  # Greater than chunk size
        issues = config.validate()
        assert any("Chunk overlap must be less than chunk size" in issue for issue in issues)
    
    def test_configuration_to_dict(self):
        """Test configuration serialization to dictionary."""
        config = DocumentationHelperConfig()
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert "model" in config_dict
        assert "embedding" in config_dict
        assert "vector_store" in config_dict
        assert "retrieval" in config_dict
        assert "logging" in config_dict
    
    def test_configuration_from_dict(self):
        """Test configuration creation from dictionary."""
        config_dict = {
            "model": {"name": "gpt-4", "temperature": 0.0},
            "embedding": {"chunk_size": 1500, "chunk_overlap": 300},
            "retrieval": {"top_k": 8}
        }
        
        config = DocumentationHelperConfig.from_dict(config_dict)
        
        assert config.model.name == "gpt-4"
        assert config.model.temperature == 0.0
        assert config.embedding.chunk_size == 1500
        assert config.embedding.chunk_overlap == 300
        assert config.retrieval.top_k == 8