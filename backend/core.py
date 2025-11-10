import os

from operator import itemgetter
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
# modern memory helpers
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "lc-doc-helper-index")

# Simple in memory store
store = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

def run_llm(query: str, session_id: str = "default_session"):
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
        {
            "context": (lambda x: x["question"]) | retriever,
            "question": RunnablePassthrough(),
            "chat_history": RunnablePassthrough(),
        }
        | prompt
        | llm
    )

    # 5️⃣ Wrap the chain with chat memory
    with_history = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",  # which key contains user message
        history_messages_key="chat_history",  # name of the memory variable
    )

    # 5️⃣+1  Run it
    result = with_history.invoke(
        {"question": query},
        config={"configurable": {"session_id": "user123"}} # TBD: make this dynamic
    )

   # Get docs separately for source display
    docs = retriever.invoke(query)

    return {
        "answer": result.content,
        "source_documents": docs,
    }



if __name__ == "__main__":
    print("\n💬 Starting test conversation...\n")

    # Start a new memory session
    session_id = "demo123"

    # First question
    result1 = run_llm("What is LangChain?", session_id=session_id)
    print("🧠 Q1:", result1["answer"], "\n")

    # Follow-up question to test memory
    result2 = run_llm("And what are embeddings?", session_id=session_id)
    print("🧠 Q2:", result2["answer"], "\n")

    # Another follow-up referencing previous context
    result3 = run_llm("Can you summarize both answers?", session_id=session_id)
    print("🧠 Q3:", result3["answer"])

    print("\n💬 Finishing test conversation.\n")
