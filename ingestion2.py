import os
from dotenv import load_dotenv

load_dotenv()

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import ReadTheDocsLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=True,
    chunk_size=50,
    retry_min_seconds=10
)

def ingest_docs():
    loader = ReadTheDocsLoader("langchain-docs/langchain.readthedocs.io/en/v0.1")
    
    raw_documents = loader.load()
    print(f"ReadTheDocsLoader: Loaded {len(raw_documents)} documents from ReadTheDocs.")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    documents = text_splitter.split_documents(raw_documents)
    print(f"TextSplitter: Split into {len(documents)} chunks.")
    
    for doc in documents:
        new_url = doc.metadata["source"]
        new_url = new_url.replace("langchain-docs", "https:/")
        doc.metadata.update({"source": new_url})
        
    print(f"Going to add {len(documents)} document chunks to Pinecone vector store.")
    PineconeVectorStore.from_documents(
        documents, embeddings, index_name=os.getenv("PINECONE_INDEX_NAME")
    )
    print("Ingestion completed.")
    
if __name__ == "__main__":
    ingest_docs()