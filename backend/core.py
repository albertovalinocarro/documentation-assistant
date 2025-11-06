import os

from dotenv import load_dotenv
from langchain.chains.retrieval import create_retrieval_chain

load_dotenv()

from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Implement the retrieval-based documentation helper function
def run_llm(query:str):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create the Pinecone vector store
    doc_search = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings
    )
    chat = ChatOpenAI(
        temperature=0,
        verbose=True
    )

    # Create the retrieval-based QA chain
    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    # Create the stuff documents chain
    stuff_documents_chain = create_stuff_documents_chain(
        chat, retrieval_qa_chat_prompt
    )
    
    # Create the retrieval chain
    qa = create_retrieval_chain(
        retriever=doc_search.as_retriever(),
        combine_docs_chain=stuff_documents_chain
    )
    result = qa.invoke({"input": query})

    return result


if __name__ == "__main__":
    res = run_llm(query="What is a LangChain Chain?")
    print(res["answer"])