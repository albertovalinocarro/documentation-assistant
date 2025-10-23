"""
Basic usage example for the documentation helper package.
"""

import os
from documentation_helper import (
    DocumentationHelper,
    DocumentationHelperConfig,
    setup_logging,
    validate_environment
)

def main():
    """Main example function."""
    # Set up logging
    logger = setup_logging(level="INFO")
    logger.info("Starting documentation helper example")
    
    # Validate environment
    validation = validate_environment()
    if not validation["valid"]:
        logger.error("Environment validation failed:")
        for issue in validation["issues"]:
            logger.error(f"  - {issue}")
        return
    
    if validation["warnings"]:
        logger.warning("Environment warnings:")
        for warning in validation["warnings"]:
            logger.warning(f"  - {warning}")
    
    # Create configuration
    config = DocumentationHelperConfig()
    
    # Validate configuration
    config_issues = config.validate()
    if config_issues:
        logger.error("Configuration issues:")
        for issue in config_issues:
            logger.error(f"  - {issue}")
        return
    
    # Initialize documentation helper
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    # Example: Ingest documents (placeholder)
    documents_path = "./documents"  # Change this to your documents directory
    if os.path.exists(documents_path):
        logger.info(f"Ingesting documents from: {documents_path}")
        doc_helper.ingest_documents(
            documents_path=documents_path,
            chunk_size=config.embedding.chunk_size,
            chunk_overlap=config.embedding.chunk_overlap
        )
    else:
        logger.warning(f"Documents directory not found: {documents_path}")
    
    # Example: Query the documentation
    questions = [
        "What is this documentation about?",
        "How do I get started?",
        "What are the main features?",
    ]
    
    for question in questions:
        logger.info(f"Asking: {question}")
        result = doc_helper.query(question, top_k=config.retrieval.top_k)
        logger.info(f"Answer: {result['answer']}")
        print(f"\nQ: {question}")
        print(f"A: {result['answer']}")
        print("-" * 50)
    
    # Example: Get similar documents
    search_query = "installation guide"
    logger.info(f"Searching for similar documents: {search_query}")
    similar_docs = doc_helper.get_similar_documents(search_query, top_k=3)
    
    if similar_docs:
        print(f"\nSimilar documents for '{search_query}':")
        for i, doc in enumerate(similar_docs, 1):
            print(f"{i}. {doc.get('source', 'Unknown source')}")
    else:
        print(f"No similar documents found for '{search_query}'")
    
    logger.info("Example completed successfully")


if __name__ == "__main__":
    main()