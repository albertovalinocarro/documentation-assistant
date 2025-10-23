"""
Command-line interface for the documentation helper package.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from documentation_helper import (
    DocumentationHelper,
    DocumentationHelperConfig,
    setup_logging,
    validate_environment,
    load_config,
    create_default_config,
    save_config
)


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Documentation Helper CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Initialize a new configuration
  doc-helper init

  # Ingest documents from a directory
  doc-helper ingest ./documents

  # Query the documentation
  doc-helper query "How do I install this package?"

  # Interactive mode
  doc-helper interactive

  # Use custom configuration
  doc-helper --config ./my_config.json query "What is this about?"
        """
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        help="Log file path"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Init command
    init_parser = subparsers.add_parser("init", help="Initialize configuration")
    init_parser.add_argument(
        "--output", "-o",
        type=str,
        default="./config.json",
        help="Output configuration file path"
    )
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument(
        "path",
        type=str,
        help="Path to documents directory or file"
    )
    ingest_parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Text chunk size"
    )
    ingest_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Text chunk overlap"
    )
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query documentation")
    query_parser.add_argument(
        "question",
        type=str,
        help="Question to ask"
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top results to return"
    )
    
    # Search command
    search_parser = subparsers.add_parser("search", help="Search similar documents")
    search_parser.add_argument(
        "query",
        type=str,
        help="Search query"
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return"
    )
    
    # Interactive command
    subparsers.add_parser("interactive", help="Start interactive mode")
    
    # Validate command
    subparsers.add_parser("validate", help="Validate environment and configuration")
    
    return parser


def load_configuration(config_path: Optional[str]) -> DocumentationHelperConfig:
    """Load configuration from file or create default."""
    if config_path and Path(config_path).exists():
        config_dict = load_config(config_path)
        return DocumentationHelperConfig.from_dict(config_dict)
    else:
        return DocumentationHelperConfig()


def cmd_init(args) -> int:
    """Initialize configuration file."""
    config = create_default_config()
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if save_config(config, str(output_path)):
        print(f"Configuration initialized at: {output_path}")
        return 0
    else:
        print(f"Failed to save configuration to: {output_path}")
        return 1


def cmd_validate(args, config: DocumentationHelperConfig) -> int:
    """Validate environment and configuration."""
    print("Validating environment...")
    validation = validate_environment()
    
    if validation["valid"]:
        print("✅ Environment validation passed")
    else:
        print("❌ Environment validation failed:")
        for issue in validation["issues"]:
            print(f"  - {issue}")
    
    if validation["warnings"]:
        print("⚠️  Warnings:")
        for warning in validation["warnings"]:
            print(f"  - {warning}")
    
    print("\nValidating configuration...")
    config_issues = config.validate()
    
    if not config_issues:
        print("✅ Configuration validation passed")
    else:
        print("❌ Configuration validation failed:")
        for issue in config_issues:
            print(f"  - {issue}")
    
    return 0 if validation["valid"] and not config_issues else 1


def cmd_ingest(args, config: DocumentationHelperConfig) -> int:
    """Ingest documents from specified path."""
    if not Path(args.path).exists():
        print(f"❌ Path does not exist: {args.path}")
        return 1
    
    print(f"Ingesting documents from: {args.path}")
    
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    try:
        doc_helper.ingest_documents(
            documents_path=args.path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
        print("✅ Document ingestion completed")
        return 0
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        return 1


def cmd_query(args, config: DocumentationHelperConfig) -> int:
    """Query the documentation."""
    print(f"Question: {args.question}")
    
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    try:
        result = doc_helper.query(args.question, top_k=args.top_k)
        print(f"\nAnswer: {result['answer']}")
        
        if result.get('source_documents'):
            print(f"\nSources ({len(result['source_documents'])}):")
            for i, doc in enumerate(result['source_documents'], 1):
                print(f"  {i}. {doc.get('source', 'Unknown')}")
        
        return 0
    except Exception as e:
        print(f"❌ Error during query: {e}")
        return 1


def cmd_search(args, config: DocumentationHelperConfig) -> int:
    """Search for similar documents."""
    print(f"Searching for: {args.query}")
    
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    try:
        results = doc_helper.get_similar_documents(args.query, top_k=args.top_k)
        
        if results:
            print(f"\nFound {len(results)} similar documents:")
            for i, result in enumerate(results, 1):
                print(f"  {i}. {result.get('source', 'Unknown')}")
                if 'score' in result:
                    print(f"     Score: {result['score']:.3f}")
        else:
            print("No similar documents found.")
        
        return 0
    except Exception as e:
        print(f"❌ Error during search: {e}")
        return 1


def cmd_interactive(args, config: DocumentationHelperConfig) -> int:
    """Start interactive mode."""
    print("🤖 Documentation Helper - Interactive Mode")
    print("Type 'exit' or 'quit' to leave, 'help' for commands")
    print("-" * 50)
    
    doc_helper = DocumentationHelper(
        vector_store_path=config.vector_store.persist_directory,
        model_name=config.model.name,
        temperature=config.model.temperature
    )
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye! 👋")
                break
            elif user_input.lower() == 'help':
                print("""
Available commands:
  - Type any question to query the documentation
  - 'search <query>' to find similar documents
  - 'ingest <path>' to add new documents
  - 'exit' or 'quit' to leave
                """)
                continue
            elif user_input.startswith('search '):
                query = user_input[7:].strip()
                if query:
                    results = doc_helper.get_similar_documents(query, top_k=5)
                    if results:
                        print(f"Found {len(results)} similar documents:")
                        for i, result in enumerate(results, 1):
                            print(f"  {i}. {result.get('source', 'Unknown')}")
                    else:
                        print("No similar documents found.")
                continue
            elif user_input.startswith('ingest '):
                path = user_input[7:].strip()
                if path and Path(path).exists():
                    print(f"Ingesting documents from: {path}")
                    doc_helper.ingest_documents(path)
                    print("✅ Ingestion completed")
                else:
                    print("❌ Invalid path")
                continue
            elif not user_input:
                continue
            
            # Regular query
            result = doc_helper.query(user_input)
            print(f"\n📖 {result['answer']}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    return 0


def main() -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Set up logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level, log_file=args.log_file)
    
    # Load configuration
    config = load_configuration(args.config)
    
    # Execute command
    if args.command == "init":
        return cmd_init(args)
    elif args.command == "validate":
        return cmd_validate(args, config)
    elif args.command == "ingest":
        return cmd_ingest(args, config)
    elif args.command == "query":
        return cmd_query(args, config)
    elif args.command == "search":
        return cmd_search(args, config)
    elif args.command == "interactive":
        return cmd_interactive(args, config)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())