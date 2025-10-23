import os

from dotenv import load_dotenv
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.tools.retriever import create_retriever_tool
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "documentation-helper-index")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")


# Implement the retrieval-based documentation helper function
def run_llm(query:str):
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    doc_search = PineconeVectorStore(
        index_name=INDEX_NAME,
        api_key=PINECONE_API_KEY,
        embedding=embeddings
    )
    chat = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0,
        max_tokens=1000,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    # Create the retrieval-based QA chain
    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    # Create the stuff documents chain
    stuff_documents_chain = create_stuff_documents_chain(
        chat, retrieval_qa_chat_prompt
    )


if __name__ == "__main__":
    pass