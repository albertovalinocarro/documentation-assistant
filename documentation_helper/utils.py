"""
Utility functions and helpers for the documentation helper package.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import json
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration for the documentation helper.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to save logs
        log_format: Custom log format string
        
    Returns:
        Configured logger instance
    """
    if log_format is None:
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=[]
    )
    
    logger = logging.getLogger(__name__)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_formatter = logging.Formatter(log_format)
    console_handler.setFormatter(console_formatter)
    
    # Add handlers to root logger
    root_logger = logging.getLogger()
    root_logger.handlers.clear()  # Clear existing handlers
    root_logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_formatter = logging.Formatter(log_format)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_file}")
    
    logger.info(f"Logging configured with level: {level}")
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a JSON file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Dictionary containing configuration data
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        logging.info(f"Configuration loaded from: {config_path}")
        return config
    except FileNotFoundError:
        logging.error(f"Configuration file not found: {config_path}")
        return {}
    except json.JSONDecodeError as e:
        logging.error(f"Invalid JSON in configuration file: {e}")
        return {}


def save_config(config: Dict[str, Any], config_path: str) -> bool:
    """
    Save configuration to a JSON file.
    
    Args:
        config: Configuration dictionary to save
        config_path: Path where to save the configuration
        
    Returns:
        True if save was successful
    """
    try:
        # Ensure directory exists
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        logging.info(f"Configuration saved to: {config_path}")
        return True
    except Exception as e:
        logging.error(f"Error saving configuration: {e}")
        return False


def ensure_directory(directory_path: str) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory_path: Path to the directory
        
    Returns:
        Path object for the directory
    """
    path = Path(directory_path)
    path.mkdir(parents=True, exist_ok=True)
    logging.debug(f"Directory ensured: {path}")
    return path


def get_file_info(file_path: str) -> Dict[str, Any]:
    """
    Get information about a file.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Dictionary containing file information
    """
    path = Path(file_path)
    
    if not path.exists():
        return {"exists": False}
    
    stat = path.stat()
    
    return {
        "exists": True,
        "name": path.name,
        "stem": path.stem,
        "suffix": path.suffix,
        "size": stat.st_size,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        "is_file": path.is_file(),
        "is_directory": path.is_dir(),
        "absolute_path": str(path.absolute())
    }


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    size_index = 0
    size = float(size_bytes)
    
    while size >= 1024.0 and size_index < len(size_names) - 1:
        size /= 1024.0
        size_index += 1
    
    return f"{size:.1f} {size_names[size_index]}"


def validate_environment() -> Dict[str, Any]:
    """
    Validate that required environment variables and dependencies are available.
    
    Returns:
        Dictionary containing validation results
    """
    validation_results = {
        "valid": True,
        "issues": [],
        "warnings": []
    }
    
    # Check for required environment variables
    required_env_vars = ["OPENAI_API_KEY"]
    optional_env_vars = ["PINECONE_API_KEY", "TAVILY_API_KEY"]
    
    for var in required_env_vars:
        if not os.getenv(var):
            validation_results["valid"] = False
            validation_results["issues"].append(f"Missing required environment variable: {var}")
    
    for var in optional_env_vars:
        if not os.getenv(var):
            validation_results["warnings"].append(f"Optional environment variable not set: {var}")
    
    # Check Python version
    if sys.version_info < (3, 8):
        validation_results["valid"] = False
        validation_results["issues"].append(f"Python 3.8+ required, found {sys.version}")
    
    return validation_results


def create_default_config() -> Dict[str, Any]:
    """
    Create a default configuration dictionary.
    
    Returns:
        Default configuration dictionary
    """
    return {
        "model": {
            "name": "gpt-3.5-turbo",
            "temperature": 0.1,
            "max_tokens": 1000
        },
        "embedding": {
            "model": "text-embedding-ada-002",
            "chunk_size": 1000,
            "chunk_overlap": 200
        },
        "vector_store": {
            "type": "chroma",
            "persist_directory": "./vector_store",
            "collection_name": "documentation"
        },
        "retrieval": {
            "top_k": 5,
            "similarity_threshold": 0.7
        },
        "logging": {
            "level": "INFO",
            "file": None
        },
        "supported_formats": [".txt", ".md", ".pdf", ".docx", ".html", ".rst"],
        "created_at": datetime.now().isoformat(),
        "version": "0.1.0"
    }


def timing_decorator(func):
    """
    Decorator to measure function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    import time
    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        
        logger = logging.getLogger(func.__module__)
        logger.debug(f"{func.__name__} executed in {execution_time:.2f} seconds")
        
        return result
    
    return wrapper


class ProgressTracker:
    """Simple progress tracker for long-running operations."""
    
    def __init__(self, total: int, description: str = "Processing"):
        """
        Initialize progress tracker.
        
        Args:
            total: Total number of items to process
            description: Description of the operation
        """
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = datetime.now()
        
        logging.info(f"Starting {description}: 0/{total}")
    
    def update(self, increment: int = 1):
        """Update progress by increment."""
        self.current += increment
        percentage = (self.current / self.total) * 100
        
        if self.current % max(1, self.total // 10) == 0 or self.current == self.total:
            elapsed = datetime.now() - self.start_time
            logging.info(f"{self.description}: {self.current}/{self.total} ({percentage:.1f}%) - {elapsed}")
    
    def finish(self):
        """Mark progress as finished."""
        elapsed = datetime.now() - self.start_time
        logging.info(f"{self.description} completed: {self.total}/{self.total} (100%) - Total time: {elapsed}")