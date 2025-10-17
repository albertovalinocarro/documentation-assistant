import asyncio
import os
import ssl
import certifi

from dotenv import load_dotenv
from typing import Any, Dict, List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import (Colors, log_header, log_error, log_info, log_success, log_warning)

load_dotenv()

# https://github.com/emarco177/documentation-helper/blob/1-start-here-manual-ingestion-finish/ingestion.py

# Configure SSL context
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Initialize embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=True,
    chunk_size=50,
    retry_min_seconds=10
)

# Initialize Pinecone vector store
vectorstore = PineconeVectorStore(index_name=os.getenv("PINECONE_INDEX_NAME"), embedding=embeddings)

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=5, max_pages=1000)
tavily_crawl = TavilyCrawl()

# Helper functions
# Split URLs into chunks
def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split URLs into chunks of specified size."""
    chunks = []
    for i in range(0, len(urls), chunk_size):
        chunk = urls[i : i + chunk_size]
        chunks.append(chunk)
    return chunks
# Async extraction of document batches
async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract documents from a batch of URLs."""
    try:
        log_info(
            f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs.",
            Colors.BLUE,
        )
        docs = await tavily_extract.ainvoke(
            input={"urls": urls}
        )
        log_success(
            f"TavilyExtract: Completed batch {batch_num} - extracted {len(docs.get('results', []))} documents"
        )
        return docs
    except Exception as e:
        log_error(f"TavilyExtract: Failed to extract batch {batch_num} - {e}")
        return []
# Async extraction of all URL batches
async def async_extract(url_batches: List[List[str]]):
    log_header("DOCUMENT EXTRACTION PHASE")
    log_info(
        f"TavilyExtract: Starting concurrent extraction of {len(url_batches)} batches.",
        Colors.PURPLE,
    )
    
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Filter out exceptions or flatten results
    all_pages = []
    failed_batches = 0
    for result in results:
        if isinstance(result, Exception):
            failed_batches += 1
            log_error(f"TavilyExtract: A batch failed with exception - {result}")
        else:
            for extracted_page in result["results"]: # type: ignore
                document = Document(
                    page_content=extracted_page["raw_content"],
                    metadata={
                        "source": extracted_page["url"],
                    },
                )
                all_pages.append(document)

    log_info(
        f"TavilyExtract: Completed extraction with {len(all_pages)} documents extracted.",
        Colors.GREEN,
    )
    
    if failed_batches > 0:
        log_warning(
            f"TavilyExtract: {failed_batches} batches failed during extraction."
        )
    
    return all_pages

# Main ingestion process
async def main():
    """Main async function to orchestrate the ingestion process."""
    print("Ingestion process...")
    log_header("Documentation Ingestion Pipeline")

    log_info(
        "TavilyMap: Starting to map documentation structure from https://python.langchain.com/",
        Colors.BLUE
    )

    docs_url = os.getenv("DOCS_URL")
    if not docs_url:
        raise EnvironmentError("DOCS_URL environment variable not set.")

    site_map = tavily_map.invoke({"url": docs_url})
    log_success(f"TavilyMap: Successfully mapped {len(site_map['results'])} URLs from documentation site.")
    
    # Split URLs into batches of 20
    url_batches = chunk_urls(list(site_map['results']), 20)
    log_info(f"URL Processing: Split {len(site_map['results'])} URLs into {len(url_batches)} batches to process.", Colors.BLUE)
    
    # Extract documents asynchronously
    all_docs = await async_extract(url_batches)
    
    #Split documents into smaller chunks
    log_header("DOCUMENT SPLITTING PHASE")
    log_info(f"TextSplitter: Starting the splitting of {len(all_docs)} documents.", Colors.YELLOW)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200,
    )
    # Split documents into chunks
    splitted_docs = text_splitter.split_documents(all_docs)
    log_info(f"TextSplitter: Completed {len(splitted_docs)} chunks splitting from {len(all_docs)} documents .", Colors.GREEN)

    #return all_docs


if __name__ == "__main__":
    asyncio.run(main())