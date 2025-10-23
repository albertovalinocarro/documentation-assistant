"""
Configuration management for the documentation helper package.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for language model settings."""
    name: str = "gpt-3.5-turbo"
    temperature: float = 0.1
    max_tokens: int = 1000
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model settings."""
    model: str = "text-embedding-ada-002"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))


@dataclass
class VectorStoreConfig:
    """Configuration for vector store settings."""
    type: str = "chroma"
    persist_directory: str = "./vector_store"
    collection_name: str = "documentation"


@dataclass
class RetrievalConfig:
    """Configuration for document retrieval settings."""
    top_k: int = 5
    similarity_threshold: float = 0.7
    rerank: bool = False


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""
    level: str = "INFO"
    file: Optional[str] = None
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class DocumentationHelperConfig:
    """Main configuration class for the documentation helper."""
    model: ModelConfig = field(default_factory=ModelConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    supported_formats: List[str] = field(default_factory=lambda: [
        ".txt", ".md", ".pdf", ".docx", ".html", ".rst"
    ])
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'DocumentationHelperConfig':
        """Create configuration from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            embedding=EmbeddingConfig(**config_dict.get("embedding", {})),
            vector_store=VectorStoreConfig(**config_dict.get("vector_store", {})),
            retrieval=RetrievalConfig(**config_dict.get("retrieval", {})),
            logging=LoggingConfig(**config_dict.get("logging", {})),
            supported_formats=config_dict.get("supported_formats", [
                ".txt", ".md", ".pdf", ".docx", ".html", ".rst"
            ])
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model": {
                "name": self.model.name,
                "temperature": self.model.temperature,
                "max_tokens": self.model.max_tokens
            },
            "embedding": {
                "model": self.embedding.model,
                "chunk_size": self.embedding.chunk_size,
                "chunk_overlap": self.embedding.chunk_overlap
            },
            "vector_store": {
                "type": self.vector_store.type,
                "persist_directory": self.vector_store.persist_directory,
                "collection_name": self.vector_store.collection_name
            },
            "retrieval": {
                "top_k": self.retrieval.top_k,
                "similarity_threshold": self.retrieval.similarity_threshold,
                "rerank": self.retrieval.rerank
            },
            "logging": {
                "level": self.logging.level,
                "file": self.logging.file,
                "format": self.logging.format
            },
            "supported_formats": self.supported_formats
        }
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of issues."""
        issues = []
        
        # Check API keys
        if not self.model.api_key:
            issues.append("OpenAI API key not found in environment variables")
        
        # Check paths
        if self.vector_store.persist_directory:
            Path(self.vector_store.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Check chunk sizes
        if self.embedding.chunk_size <= 0:
            issues.append("Chunk size must be positive")
        
        if self.embedding.chunk_overlap >= self.embedding.chunk_size:
            issues.append("Chunk overlap must be less than chunk size")
        
        # Check retrieval settings
        if self.retrieval.top_k <= 0:
            issues.append("Top K must be positive")
        
        if not (0.0 <= self.retrieval.similarity_threshold <= 1.0):
            issues.append("Similarity threshold must be between 0.0 and 1.0")
        
        return issues