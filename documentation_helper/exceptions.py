"""
Custom exceptions for the documentation helper package.
"""


class DocumentationHelperError(Exception):
    """Base exception for documentation helper errors."""
    pass


class ConfigurationError(DocumentationHelperError):
    """Raised when there's an issue with configuration."""
    pass


class IngestionError(DocumentationHelperError):
    """Raised when there's an error during document ingestion."""
    pass


class RetrievalError(DocumentationHelperError):
    """Raised when there's an error during document retrieval."""
    pass


class VectorStoreError(DocumentationHelperError):
    """Raised when there's an error with the vector store."""
    pass


class EmbeddingError(DocumentationHelperError):
    """Raised when there's an error with embedding generation."""
    pass


class UnsupportedFormatError(IngestionError):
    """Raised when trying to process an unsupported file format."""
    pass


class DocumentNotFoundError(DocumentationHelperError):
    """Raised when a requested document is not found."""
    pass


class InvalidQueryError(DocumentationHelperError):
    """Raised when an invalid query is provided."""
    pass