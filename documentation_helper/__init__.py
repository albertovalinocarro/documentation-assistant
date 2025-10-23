"""
Documentation Helper Package

A LangChain-based documentation assistant for processing and querying documentation.
"""

__version__ = "0.1.0"
__author__ = "AVC"
__email__ = ""
__description__ = "A LangChain-based documentation helper"

from .core import DocumentationHelper
from .ingestion import DocumentIngestion, DocumentMetadata
from .retrieval import DocumentRetrieval, SearchResult, VectorRetriever
from .utils import setup_logging, load_config, save_config, validate_environment, create_default_config
from .config import (
    DocumentationHelperConfig,
    ModelConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    RetrievalConfig,
    LoggingConfig
)
from .exceptions import (
    DocumentationHelperError,
    ConfigurationError,
    IngestionError,
    RetrievalError,
    VectorStoreError,
    UnsupportedFormatError
)

__all__ = [
    # Core classes
    "DocumentationHelper",
    "DocumentIngestion", 
    "DocumentRetrieval",
    
    # Data classes
    "DocumentMetadata",
    "SearchResult",
    "VectorRetriever",
    
    # Configuration
    "DocumentationHelperConfig",
    "ModelConfig",
    "EmbeddingConfig", 
    "VectorStoreConfig",
    "RetrievalConfig",
    "LoggingConfig",
    
    # Utilities
    "setup_logging",
    "load_config",
    "save_config", 
    "validate_environment",
    "create_default_config",
    
    # Exceptions
    "DocumentationHelperError",
    "ConfigurationError",
    "IngestionError",
    "RetrievalError",
    "VectorStoreError",
    "UnsupportedFormatError",
]