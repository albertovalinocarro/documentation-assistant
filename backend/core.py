import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "lc-doc-helper-index")


def run_llm(query: str):
    """Run a retrieval-augmented generation query against your Pinecone index."""

    # 1️⃣ LLM and embeddings
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 2️⃣  Vector store + retriever
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # 3️⃣  Prompt template
    prompt = ChatPromptTemplate.from_template(
        """
            You are a helpful assistant that answers questions using the provided context.

            Context:
            {context}

            Question: {question}
            Answer:
        """
    )

    # 4️⃣  Build the retrieval-augmented chain (LCEL)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    # 5️⃣  Run it
    result = rag_chain.invoke(query)

   # Get docs separately for source display
    docs = retriever.invoke(query)

    return {
        "answer": result.content,
        "source_documents": docs,
    }



if __name__ == "__main__":
    result = run_llm("What is a LangChain Chain?")
    print("\n🧠 Answer:\n", result)
