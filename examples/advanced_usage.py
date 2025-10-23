"""
Advanced usage example with custom configuration.
"""

import json
from pathlib import Path
from documentation_helper import (
    DocumentationHelper,
    DocumentIngestion,
    DocumentRetrieval,
    DocumentationHelperConfig,
    setup_logging,
    load_config,
    save_config
)

def create_custom_config():
    """Create and save a custom configuration."""
    config = DocumentationHelperConfig()
    
    # Customize settings
    config.model.name = "gpt-4"
    config.model.temperature = 0.0
    config.embedding.chunk_size = 1500
    config.embedding.chunk_overlap = 300
    config.retrieval.top_k = 8
    config.retrieval.similarity_threshold = 0.8
    config.logging.level = "DEBUG"
    
    # Save configuration
    config_path = "./config/documentation_helper_config.json"
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    if save_config(config.to_dict(), config_path):
        print(f"Custom configuration saved to: {config_path}")
        return config_path
    else:
        print("Failed to save configuration")
        return None

def main():
    """Advanced example with custom configuration."""
    # Set up logging
    logger = setup_logging(level="DEBUG", log_file="./logs/doc_helper.log")
    logger.info("Starting advanced documentation helper example")
    
    # Create custom configuration
    config_path = create_custom_config()
    
    if config_path:
        # Load configuration from file
        config_dict = load_config(config_path)
        config = DocumentationHelperConfig.from_dict(config_dict)
        logger.info("Loaded custom configuration")
    else:
        # Use default configuration
        config = DocumentationHelperConfig()
        logger.info("Using default configuration")
    
    # Initialize components separately for more control
    
    # 1. Document Ingestion
    ingestion = DocumentIngestion(
        chunk_size=config.embedding.chunk_size,
        chunk_overlap=config.embedding.chunk_overlap,
        supported_formats=config.supported_formats
    )
    
    # 2. Document Retrieval
    retrieval = DocumentRetrieval(
        retriever_type="vector",
        embedding_model=config.embedding.model,
        persist_directory=config.vector_store.persist_directory
    )
    
    # 3. Main Documentation Helper
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    # Example: Process specific file types
    documents_path = "./documents"
    
    if Path(documents_path).exists():
        logger.info("Loading documents with custom ingestion settings")
        
        # Load documents
        documents = ingestion.load_documents(documents_path)
        logger.info(f"Loaded {len(documents)} document chunks")
        
        # Add to retrieval system
        if documents:
            retrieval.add_documents(documents)
            logger.info("Documents added to retrieval system")
        
        # Advanced search with filtering
        search_results = retrieval.search(
            query="API documentation",
            top_k=config.retrieval.top_k,
            filter_criteria={"file_type": ".md"}  # Only markdown files
        )
        
        if search_results:
            print("\nFiltered search results (Markdown files only):")
            for i, result in enumerate(search_results, 1):
                print(f"{i}. Score: {result.score:.3f} | Source: {result.source}")
                print(f"   Content preview: {result.content[:100]}...")
                print()
    
    # Example: Batch processing with progress tracking
    from documentation_helper.utils import ProgressTracker
    
    batch_queries = [
        "How to install the package?",
        "What are the configuration options?",
        "How to use the API?",
        "What are the supported file formats?",
        "How to troubleshoot common issues?"
    ]
    
    print("\nBatch processing queries:")
    progress = ProgressTracker(len(batch_queries), "Processing queries")
    
    results = []
    for query in batch_queries:
        result = doc_helper.query(query)
        results.append({"query": query, "answer": result["answer"]})
        progress.update()
    
    progress.finish()
    
    # Display results
    print("\nBatch Query Results:")
    print("=" * 60)
    for i, result in enumerate(results, 1):
        print(f"{i}. Q: {result['query']}")
        print(f"   A: {result['answer']}")
        print("-" * 60)
    
    # Example: Export configuration summary
    config_summary = {
        "configuration": config.to_dict(),
        "supported_formats": ingestion.get_supported_formats(),
        "document_count": retrieval.get_document_count(),
    }
    
    summary_path = "./config/session_summary.json"
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_path, 'w') as f:
        json.dump(config_summary, f, indent=2)
    
    logger.info(f"Session summary saved to: {summary_path}")
    logger.info("Advanced example completed successfully")

if __name__ == "__main__":
    main()