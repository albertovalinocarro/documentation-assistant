#!/usr/bin/env python3
"""
Installation and setup script for the documentation helper package.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"STDOUT: {e.stdout}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print(f"❌ Python 3.8+ required, found {sys.version}")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True


def install_package(development=False):
    """Install the package."""
    if development:
        # Install in development mode with dev dependencies
        command = 'pip install -e ".[dev]"'
        description = "Installing package in development mode"
    else:
        # Install in regular mode
        command = "pip install -e ."
        description = "Installing package"
    
    return run_command(command, description)


def create_sample_config():
    """Create a sample configuration file."""
    config_dir = Path("./config")
    config_dir.mkdir(exist_ok=True)
    
    config_content = """{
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
    "similarity_threshold": 0.7,
    "rerank": false
  },
  "logging": {
    "level": "INFO",
    "file": null,
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  },
  "supported_formats": [".txt", ".md", ".pdf", ".docx", ".html", ".rst"]
}"""
    
    config_file = config_dir / "sample_config.json"
    with open(config_file, 'w') as f:
        f.write(config_content)
    
    print(f"✅ Sample configuration created at: {config_file}")
    return True


def create_sample_env():
    """Create a sample .env file."""
    env_content = """# OpenAI API Key (Required)
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Pinecone API Key (for Pinecone vector store)
# PINECONE_API_KEY=your_pinecone_api_key_here

# Optional: Tavily API Key (for web search features)
# TAVILY_API_KEY=your_tavily_api_key_here

# Optional: Other configuration
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=your_langsmith_api_key_here
"""
    
    env_file = Path(".env.example")
    with open(env_file, 'w') as f:
        f.write(env_content)
    
    print(f"✅ Sample environment file created at: {env_file}")
    print("📝 Copy .env.example to .env and add your API keys")
    return True


def create_directories():
    """Create necessary directories."""
    directories = [
        "./documents",
        "./vector_store", 
        "./logs",
        "./config"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Directory created: {directory}")
    
    return True


def main():
    """Main installation function."""
    print("🚀 Documentation Helper Package Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Parse command line arguments
    development = "--dev" in sys.argv
    
    print(f"📦 Installation mode: {'Development' if development else 'Standard'}")
    
    # Install package
    if not install_package(development):
        print("❌ Installation failed")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Create sample files
    create_sample_config()
    create_sample_env()
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Copy .env.example to .env and add your API keys")
    print("2. Try the CLI: doc-helper --help")
    print("3. Run the basic example: python examples/basic_usage.py")
    print("4. Check the documentation in PACKAGE_README.md")
    
    if development:
        print("\nDevelopment tools available:")
        print("- Run tests: pytest")
        print("- Format code: black documentation_helper/")
        print("- Type checking: mypy documentation_helper/")


if __name__ == "__main__":
    main()