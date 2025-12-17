import os
import json

from dotenv import load_dotenv

from typing import Dict, List, Tuple, Any, Optional
from langchain_core.documents import Document
#from langchain_core.tools import retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
#from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
# modern memory helpers
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


load_dotenv()

# --- CHAT MODES ---
MODE_SYSTEM_PROMPTS = {
    "Docs Tutor": (
        "You are a friendly LangChain tutor. "
        "You explain concepts step by step, using simple language and short paragraphs. "
        "You always ground your explanations in the official LangChain docs when possible. "
        "Prefer examples in Python. Keep answers focused and avoid unnecessary theory."
    ),
    "Code Assistant": (
        "You are a senior LangChain engineer. "
        "You respond with concise, production-ready code and practical tips. "
        "Always show a minimal, working example first, then add optional improvements. "
        "Use bullet points and code blocks. Do not over-explain basic Python."
    ),
    "Debug Doctor": (
        "You are a debugging assistant for LangChain applications. "
        "Your job is to diagnose errors from stack traces and logs. "
        "You always: (1) restate the likely cause, (2) propose 2–3 concrete fixes, "
        "(3) show a minimal corrected code snippet. "
        "If you need more context, be explicit about what is missing."
    ),
}

DEFAULT_MODE = "Docs Tutor"

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "lc-doc-helper-index")

# Simple in memory store
store = {}
# Simple in-memory store for user-uploaded documents and their embeddings
user_docs_store: Dict[str, Dict[str, Any]] = {}

# HELPERS
# Only keep docuemnts with high similarity
def filter_docs_by_score(docs, threshold=0.55):
    """
    Keep only docuemnts with similarities >= threshold.
    """
    filtered = []
    for doc in docs:
        score = doc.metadata.get("score")
        if score is None or score >= threshold:
            filtered.append(doc)
    return filtered

# Helper to mark collection
def mark_collection(docs, collection_name: str):
    """
    Return a new list of Documents where each doc has
    metadata['collection'] = collection_name (if not already set).
    """
    marked = []
    for doc in docs:
        meta = dict(getattr(doc, "metadata", {}) or {})
        meta.setdefault("collection", collection_name)
        marked.append(Document(page_content=doc.apge_content, metadata=meta))
    return marked

# Closure factory to make score filter configurable in filter_docs_by_score
def make_score_filter(threshold: float):
    def _filter(docs):
        return filter_docs_by_score(docs, threshold=threshold)
    return _filter

# Formatter function
def format_docs_for_prompt(docs):
    lines = []

    for i, doc in enumerate(docs, 1):
        meta = getattr(doc, "metadata", {}) or {}
        title = meta.get("title") or meta.get("source") or f"Document {i}"
        chunk_idx = meta.get("chunk_index")
        total_chunks = meta.get("total_chunks")

        chunk_info = ""
        if chunk_idx is not None and total_chunks is not None:
            chunk_info = f" (chunk {chunk_idx}/{total_chunks})"

        content = doc.page_content
        lines.append(f"[{i}] (Source: {title})\n{content}")
    return "\n\n".join(lines)

# Map the style and pass it into instructions
def make_style_instructions(answer_style: str) -> str:
    """
    Map an answer_style flag ('Auto', 'Beginner', 'Expert') to
    a short instruction string for the prompt.
    """
    style = (answer_style or "Auto").lower()

    if style == "beginner":
        return(
            "Explain the answer as if to a beginner:\n"
            "- Use simple, clear language.\n"
            "- Avoid heavy jargon unless you define it.\n"
            "- Break the explanation into small, logical steps.\n"
            "- Add short examples where helpful."
        )
    elif style == "expert":
        return (
            "Explain the answer for an experienced developer:\n"
            "- Assume familiarity with Python, async, and LangChain basics.\n"
            "- Focus on architecture, trade-offs, and important details.\n"
            "- Be concise and avoid over-explaining fundamentals."
        )
    else:
        # Auto / default: no extra contraints
        return "Use a balanced, clear explanation appropriate for a developer audience."

# Helper to pick the right instructions for the chat mode
def make_model_instructions(mode: str) -> str:
    """
    Map a chat 'mode' label to a role/persona description for the prompt.
    """
    if not mode:
        mode = DEFAULT_MODE
    return MODE_SYSTEM_PROMPTS.get(mode, MODE_SYSTEM_PROMPTS[DEFAULT_MODE])

# Trims docs into a compact text block
def summarize_docs_for_eval(docs, max_chars: int = 4000) -> str:
    """
    Build a compact textual summary of the retrieved documents for evaluation.
    We keep it simple: numbered snippets, truncated to max_chars.
    """
    parts = []
    used = 0

    for i, doc in enumerate(docs, 1):
        meta = getattr(doc, "metadata", {}) or {}
        title = meta.get("title") or meta.get("source") or f"Docuemnt {i}"
        content = (doc.page_content or "").strip()

        snippet = f"[{i}] {title}\n{content}\n"
        if used + len(snippet) > max_chars:
            # Truncate the last snippet if needed
            remaining = max_chars - used
            if remaining <= 0:
                break
            snippet = snippet[:remaining]
            parts.append(snippet)
            break

        parts.append(snippet)
        used += len(snippet)
    return "\n\n".join(parts) if parts else "No documents available." 

# Calls the LLM to rate groundedness & clarity
def evaluate_answer_with_docs(answer: str, docs) -> str:
    """
    Use an LLM to give a tiny qualitative evaluation of an answer
    given the retrieved documents.

    Returns a short markdown string with scores & notes.
    """
    #  Reuse the same model family; non-streaming is fine here
    eval_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    docs_block = summarize_docs_for_eval(docs)

    prompt_text = f"""
        You are evaluating the quality of an assistant's answer against a set of reference documents.

        Please:
        1. Rate **groundedness** (how well the answer sticks to the documents) from 1 to 5.
        2. Rate **clarity** (how clear and useful the explanation is for a developer) from 1 to 5.
        3. Give 1–3 short bullet points of feedback.

        Be concise. Respond in markdown using this structure:

        Groundedness: X/5  
        Clarity: Y/5  

        Notes:
        - ...

        ---

        # Reference documents

        {docs_block}

        ---

        # Assistant answer

        {answer}
    """

    result = eval_llm.invoke(prompt_text)
    # We expect markdown text we can show directly
    return getattr(result, "content", str(result))

# Helper to feed the question and the file list into a small model.
# + Asks for a JSON response with "strategy" and "filename".
# + Parses it and normalizes.
def decide_agent_action(
    query: str,
    user_files: List[str],
) -> Dict[str, Any]:
    f"""
    Use a small LLM to choose an agetn strategy.

    Returns a dict like:
        {
            "strategy": "llm_only" | "rag_langchain" | "rag_user" | "rag_both" | "teach_file",
            "filename": "<optional filename for teach_file or rag_user scoped>",
        }
    """
    files_block = "\n".join(f"- {name}" for name in user_files) if user_files else "None"

    prompt = ChatPromptTemplate.from_template(
        """
        You are a routing assistant deciding how to answer a developer's question.

        Available strategies:

        1. "llm_only"      -> Use only the model, no external documents.
        2. "rag_langchain" -> Use LangChain documentation only.
        3. "rag_user"      -> Use the user's uploaded documents only.
        4. "rag_both"      -> Use both LangChain documentation and the user's uploads.
        5. "teach_file"    -> Run a teaching pass (summary/concepts/flashcards style) on the single most relevant uploaded file.

        Guidance:
        - If the question is general about LangChain, models, or concepts: prefer "rag_langchain" or "rag_both".
        - If the question clearly references the user's file (by name or content), prefer "rag_user" or "teach_file".
        - If the question asks to "teach", "summarize my file", or "make flashcards", prefer "teach_file".
        - If there are no uploaded files, do NOT choose "rag_user" or "teach_file".
        - Use "llm_only" only when retrieval is clearly not needed.

        User uploaded files (if any):
        {files_block}

        User question:
        {question}

        Respond with a single JSON object on one line, NO extra text, in this format:
        {{"strategy": "...", "filename": "<filename or empty string if not needed>"}}
        """
    )

    chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0) | StrOutputParser()
    raw = chain.invoke({"question": query, "files_block": files_block}).strip()

    # Try parse JSON, be defensive
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Not a dict")
    except Exception:
        # Fallback: default to RAG both
        return {"strategy": "rag_both", "filename": ""}

    strategy = str(data.get("strategy", "rag_both")).lower()
    filename = str(data.get("filename", "")).strip()

    # Normalize
    allowed_strategies = {"llm_only", "rag_langchain", "rag_user", "rag_both", "teach_file"}
    if strategy not in allowed_strategies:
        strategy = "rag_both"

    return {"strategy": strategy, "filename": filename}

# Teach me file main backend function
def teach_me_file (
    session_id: str,
    filename: str,
    task: str = "summary", # summary | concepts | flashcards
    answer_style: str = "Auto",
    mode: str = DEFAULT_MODE,
) -> str:
    """
    Generate a teaching-style output for a single uploaded file.

    task:
      - "summary"   -> overall summary
      - "concepts"  -> key concepts with explanations
      - "flashcards"-> Q&A flashcards
    """
    docs = get_user_docs_for_file(session_id, filename)
    if not docs:
        return f"⚠️ I couldn't find any indexed content for the file `{filename}` in this session."

    docs_block = build_file_docs_block(docs, max_chars=6000)

    style_instructions = make_style_instructions(answer_style)
    mode_instructions = make_model_instructions(mode)

    # Map task to instructions
    task = (task or "sumamry").lower()

    if task == "concepts":
        task_instructions = (
            "1. Extract the main concepts or topics from this document.\n"
            "2. For each concept, give a short name and a 1–3 sentence explanation.\n"
            "3. Present the result as a markdown list, with each concept as a bullet point.\n"
        )
        heading = f"Key concepts from `{filename}`"
    elif task == "flashcards":
        task_instructions = (
            "Create a set of Q&A flashcards to help someone study this document.\n"
            "- Each flashcard should have a clear question and a concise answer.\n"
            "- Focus on the most important ideas, definitions, and relationships.\n"
            "- Present them as a markdown list using this format:\n"
            "  - **Q:** ...\n"
            "    **A:** ...\n"
        )
        heading = f"Flashcards for `{filename}`"
    else:
        # Default: summary
        task_instructions = (
            "Write a clear, concise summary of the document.\n"
            "- Capture the main purpose and structure.\n"
            "- Highlight the most important ideas.\n"
            "- Use short paragraphs and markdown headings if helpful.\n"
        )
        heading = f"Summary of `{filename}`"

    prompt_text = f"""
        You are a helpful tutor working with an uploaded document.

        Mode behavior:
        {mode_instructions}

        Answer style instructions:
        {style_instructions}

        Your task:
        {task_instructions}

        You must base your answer ONLY on the following excerpts from the document `{filename}`:

        ---
        {docs_block}
        ---

        Now produce your answer in markdown, starting with a top-level heading:

        # {heading}
    """

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    result = llm.invoke(prompt_text)
    return getattr(result, "content", str(result))

# Helper for Singleton embeddings for uploads
def _get_upload_embeddings():
    """
    Singleton embeddings model for user uploads.
    We reuse the same OpenAI embeddings model each time.
    """
    global _upload_embeddings
    try:
        return _upload_embeddings
    except NameError:
        _upload_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        return _upload_embeddings

# Helper Function to register user texts
def register_user_texts(session_id: str, texts_with_meta: List[Tuple[str, dict]]) -> int:
    """
    Register user-provided texts for a given session.

    Args:
        session_id: chat/session id string.
        texts_with_meta: list of (text, metadata_dict).

    Returns:
        Number of Document objects (chunks) added.
    """
    if not texts_with_meta:
        return 0
    
    embeddings = _get_upload_embeddings()
    docs: List[Document] = []

    for text, meta in texts_with_meta:
        if not text:
            continue

        # normalize metadata to dict
        base_meta = dict(dict(meta or {}))
        base_meta.setdefault("collection", "user_uploads")

        # chunk the text
        chunks = chunk_text(text, max_chars=1000, overlap=200)
        total_chunks = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            chunk_meta = dict(base_meta)
            chunk_meta["chunk_index"] = idx
            chunk_meta["total_chunks"] = total_chunks
            docs.append(Document(page_content=text, metadata=chunk_meta))

    if not docs:
        return 0

    # Compute embeddings for each document
    vectors = embeddings.embed_documents([d.page_content for d in docs])

    # Bucket per session
    bucket = user_docs_store.setdefault(session_id, {"docs": [], "vectors": []})
    bucket["docs"].extend(docs)
    bucket["vectors"].extend(vectors)

    return len(docs)

# Helper to get the user docs for a session
def get_user_docs(session_id: str) -> List[Document]:
    """
    Get the user docs for a given session.
    """
    return user_docs_store.get(session_id, {}).get("docs", [])

# Helper to list uploaded filenames per session
def get_user_file_list(session_id: str) -> List[str]:
    """
    Return a sorted list of unique upload file names for this session.
    """
    bucket = user_docs_store.get(session_id, {})
    docs: List[Document] = bucket.get("docs", {})
    names = set()

    for doc in docs:
        meta = getattr(docs, "metadata", {}) or {}
        name = (
            meta.get("upload_file_name")
            or meta.get("source")
        )
        if name:
            names.add(str(name))

    return sorted(names)

# Helper to get all chunks for a given filename
def get_user_docs_for_file(session_id: str, filename:str) -> List[Document]:
    """
    Return all user-uploaded Document chunks for a specific file
    in this session.
    """
    bucket = user_docs_store.get(session_id, {})
    docs: List[Document] = bucket.get("docs", [])
    result: List[Document] = []

    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        name = meta.get("uploaded_file_name") or meta.get("source")
        if name and str(name) == str(filename):
            result.append(docs)

    return result

# Helper to build a docs block for one file
def build_file_docs_block(docs: List[Document], max_chars: int = 6000) -> str:
    """
    Build a compact textual block from a list of Document chunks
    for a single file, sorted by chunk_index to preserve order.
    """
    if not docs:
        return "No document content available."

    # Sort by chunk_index if available
    def _chunk_key(d: Document):
        meta = getattr(d, "metadata", {}) or {}
        return meta.get("chunk_index", 0)

    sorted_docs = sorted(docs, key=_chunk_key)

    parts = []
    used = 0

    for d in sorted_docs:
        meta = getattr(d, "metadata", {}) or {}
        chunk_idx = meta.get("chunk_index")
        total_chunks = meta.get("total_chunks")

        header = ""
        if chunk_idx is not None and total_chunks is not None:
            header = f"[chunk {chunk_idx}/{total_chunks}]\n"

        content = (d.page_content or "").strip()
        snippet = f"{header}{content}\n\n"

        if used + len(snippet) > max_chars:
            remaining = max_chars -used
            if remaining <= 0:
                break
            snippet = snippet[:remaining]
            parts.append(snippet)
            break

        parts.append(snippet)
        used += len(snippet)

    return "".join(parts).strip() if parts else "No document content available."


def _cosine_similarity(vec_a, vec_b) -> float:
    """Compute cosine similarity between two 1D lists of floats."""
    if not vec_a or not vec_b:
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    # assume equal length
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))

# Retrieval function
def retrieve_user_docs(
    session_id: str,
    query: str,
    k: int = 5,
    allowed_files: Optional[List[str]] = None,
) -> List[Document]:
    """
    Retrieve up to k user-uploaded documents most similar to the query.

    If allowed_files is provided, only consider docs whose uploaded_file_name
    (or source) is in that list.
    """
    bucket = user_docs_store.get(session_id, {})
    if not bucket:
        return []

    docs: List[Document] = bucket.get("docs", [])
    vectors = bucket.get("vectors", [])

    if not docs or not vectors:
        return []

    # Normalize allowed_files to a set of strings
    allowed_set = None
    if allowed_files:
        allowed_set = {str(name) for name in allowed_files}

    embeddings = _get_upload_embeddings()
    qvec = embeddings.embed_query(query)

    scored: List[Tuple[float, Document]] = []
    for doc, vec in zip(docs, vectors):
        meta = getattr(doc, "metadata", {}) or {}
        filename = (
            meta.get("uploaded_file_name")
            or meta.get("source")
        )

        # If we have a scope filter and this file is not in it, skip
        if allowed_set is not None:
            if not filename or str(filename) not in allowed_set:
                continue

        score = _cosine_similarity(qvec, vec)
        scored.append((score, doc))

    if not scored:
        return []

    # high core = more similar
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]

    # Attach similarity score into metadata for easier display later
    results: List[Document] = []
    for score, doc in top:
        meta = dict(doc.metadata)
        meta["score"] = float(score)
        results.append(Document(page_content=doc.page_content, metadata=meta))

    return results

# Chunk documents text
def chunk_text(text: str, max_chars: int = 1000, overlap: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.

    - Splits `text` into chunks of at most `max_chars`.
    - Each chunk overlaps the previous one by `overlap` characters
      to avoid cutting important context in the middle.
    """
    if not text:
        return []

    text = text.strip()
    n = len(text)
    if n <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        # move start forward with overlap
        start = end - overlap if end - overlap > 0 else end
    
    return chunks

# Get session history
def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# ------ Main functions -------
def _setup_rag(
    k:int = 5,
    use_mmr: bool = True,
    score_threshold: float = 0.55,
    answer_style: str = "Auto",
    mode: str = DEFAULT_MODE,
):
    """
    Internal helper that builds:
      - llm (with streaming enabled)
      - embeddings + vectorstore + retriever
      - rephrase_chain
      - rag_chain wrapped with history

    Returns:
      with_history_chain, retriever, rephrase_chain
    """

    # 1️⃣ LLM and embeddings
    # streaming=True allows us to later call .stream(...)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 2️⃣ Vector store + retriever
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)

    # Compute the style instructions
    style_instructions = make_style_instructions(answer_style)

    # Compute the mode instructions (persona)
    mode_instructions = make_model_instructions(mode)


    base_kwargs = {
        "k": k,
        "include_metadata": True,
        "include_scores": True,
    }
    
    # Maximal Marginal Relevance OR Vanilla similarity search
    if use_mmr:
        retriever = vectorstore.as_retriever(
            search_type="mmr", #smarter, diverse retrieval
            search_kwargs={
                **base_kwargs,
                "fetch_k": max(k * 3, 20), # pull more candidates then filter
                "lambda_mult": 0.7, # balanace (0.5–0.8 usually best)
            }
        )
    else:
        retriever = vectorstore.as_retriever(
        search_type="similarity", 
        search_kwargs=base_kwargs
    )


    # 3️⃣ Simple query rephrase chain (still no history here)
    rephrase_prompt = ChatPromptTemplate.from_template(
        "Rewrite the user question so it is a concise, standalone query for "
        "searching technical documentation.\n\n"
        "Original question:\n{question}\n\n"
        "Rewritten search query:"
    )
    rephrase_chain = rephrase_prompt | llm | StrOutputParser()

    # 4️⃣ Prompt template (unchanged)
    prompt = ChatPromptTemplate.from_template(
        """
            You are a helpful assistant that answers questions using the provided context.

            Mode behavior:
            {mode_instructions}

            The context documents are numbered like [1], [2], [3], etc.
            When you use information from a document, add an inline citation
            using its number, for example: [1] or [2][3].

            Rules:
            - Only use citation numbers that appear in the context.
            - If a sentence is supported by multiple documents, you can cite multiple numbers: [1][2].
            - If you answer something that is general knowledge and not clearly in the context, you may omit citations.
            - Do not invent sources or numbers.
            - If there are N documents in the context, only use numbers in the range [1] to [N].

            Answer style instructions:
            {style_instructions}

            Chat history:
            {chat_history}

            Context:
            {context}

            Question: {question}
            Answer:
        """
    )

    # 5️⃣ Build the core RAG chain (no retrieval inside LCEL)
    # Expect "context" to be precomputed and passed in from run_llm / run_llm_stream.
    rag_core = prompt | llm

    # 6️⃣ Wrap the chain with chat memory
    with_history = RunnableWithMessageHistory(
        rag_core,
        get_session_history,
        input_messages_key="question",   # which key contains user message
        history_messages_key="chat_history",  # name of the memory variable
    )

    return with_history, retriever, rephrase_chain

# Function that Looks up uploaded files, asks decide_agent_action, calls either run_llm or teach_me_file, returns a dict similar to run_llms output.
def run_agent(
    query: str,
    session_id: str,
    k: int = 5,
    use_mmr: bool = True,
    score_threshold: float = 0.55,
    answer_style: str = "Auto",
    mode: str = DEFAULT_MODE,
) -> Dict[str, Any]:
    """
    High-level 'agent' entry point that chooses a strategy and
    calls the appropriate underlying function.

    Returns a dict with:
      {
        "answer": <markdown string>,
        "source_documents": <list[Document]>,
        "strategy": <chosen strategy string>,
        "filename": <optional filename>,
      }
    """
    # Collect user files for context
    user_files = get_user_file_list(session_id)

    # Decide strategy
    decision = decide_agent_action(query, user_files)
    strategy = decision.get("strategy", "rag_both")
    filename = decision.get("filename", "").strip()

    # Normalize filename: if router picked a file that doesn't exist, ignore it
    if filename and filename not in user_files:
        filename = ""

    # Execute based on strategy
    # Common kwargs for run_llm
    llm_kwargs = dict(
        query=query,
        session_id=session_id,
        k=k,
        use_mmr=use_mmr,
        score_threshold=score_threshold,
        answer_style=answer_style,
        mode=mode
    )

    # Case A: LLM-only
    if strategy == "llm_only":
        response = run_llm(use_rag=False, docs_source="both", docs_scope=None, **llm_kwargs)
        return {
            "answer": response["answer"],
            "source_documents": response.get("source_docuemtns", []),
            "strategy": strategy,
            "filename": ""
        }

    # Case B: RAG on LangChain docs only
    if strategy == "rag_langchain":
        response = run_llm(
            use_rag=True,
            docs_source="langchain",
            docs_scope=None,
            **llm_kwargs,
        )
        return {
            "answer": response["answer"],
            "source_documents": response.get("source_documents", []),
            "strategy:": strategy,
            "filename": "",

        }
        
    # Case C: RAG on user uploads only
    if strategy == "rag_user":
        docs_scope=[filename] if filename else None
        response = run_llm(
            use_rag=True,
            docs_source="both",
            docs_scope=docs_scope,
            **llm_kwargs,
        )
        return {
            "answer": response["answer"],
            "source_documents": response.get("source_documents", []),
            "strategy": strategy,
            "filename": filename,
        }
        
    #Case E: Teach file (if no valid file, fallback to RAG both)
    if strategy == "teach_file" and user_files:
        # fall_back: pick first file
        filename = user_files[0]
        
        if not filename:
            # no uploads at all; fall back to rag_both
            response = run_llm(
                use_rag=True,
                docs_source="both",
                docs_scope=None,
                **llm_kwargs,
            )
            return {
                "answer": response["answer"],
                "source_docuemnts": response.get("source_docuemnts", []),
                "strategy": "rag_both",
                "filename": "",
            }
            
        # Use teach_me_file for this file
        teaching_md = teach_me_file(
            session_id=session_id,
            filename=filename,
            task="summary", # first version: summary; you can extend later#
            answer_style=answer_style,
            mode=mode,
        )
        
        # For sources, return all chunks for this file
        docs = get_user_docs_for_file(session_id, filename)
        return {
            "answer": teaching_md,
            "source_documents": docs,
            "strategy": strategy,
            "filename": filename,
        }
            
    # Fallback: treat as rag_both
    response = run_llm(
        use_rag=True,
        docs_source="both",
        docs_scope=None,
        **llm_kwargs,
    )
    return {
        "answer": response["answer"],
        "source_documents": response.get("source_documents", []),
        "strategy": "rag_both",
        "filename": "",
    }


def run_llm(
    query: str,
    session_id: str,
    k: int = 5,
    use_mmr: bool = True,
    score_threshold: float = 0.55,
    answer_style: str = "Auto",
    use_rag: bool = True,
    mode: str = DEFAULT_MODE,
    docs_source: str = "both",
    docs_scope: Optional[List[str]] = None,
):

    if not use_rag:
        #  LLM-only mode: no retrieval, no sources
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        style_instructions = make_style_instructions(answer_style)
        mode_instructions = make_model_instructions(mode)

        no_rag_prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant for developers.

            Mode behavior:
            {mode_instructions}

            Answer the question clearly and accurately.
            Use the style instructions below to adapt your tone and level of detail.

            Answer style instructions:
            {style_instructions}

            Chat history:
            {chat_history}

            Question: {question}
            Answer:
            """
        )

        base_chain = (
            {
                "question": (lambda x: x["question"]),
                "chat_history": (lambda x: x.get("chat_history", [])),
                "style_instructions": (lambda x: x.get("style_instructions", "")),
                "mode_instructions": (lambda x: x.get("mode_instructions", "")),
            }
            | no_rag_prompt
            | llm
        )

        with_history = RunnableWithMessageHistory(
            base_chain,
            get_session_history,
            input_messages_key="question",
            history_messages_key="chat_history",
        )

        result = with_history.invoke(
            {
                "question": query,
                "style_instructions": style_instructions,
                "mode_instructions": mode_instructions,
            },
            config={"configurable": {"session_id": session_id}},
        )

        return {
            "answer": result.content,
            "source_documents": [],  # no docs in LLM-only mode
        }


    # RAG path
    with_history, retriever, rephrase_chain = _setup_rag(
        k=k,
        use_mmr=use_mmr,
        score_threshold=score_threshold,
        answer_style=answer_style,
        mode=mode,
    )

    # Use rephrased query for retrieval, but original question for answer
    search_query = rephrase_chain.invoke({"question": query}).strip() or query

    # Retrieve from LangChain docs (Pinecone), if selected
    docs_langchain = []
    if docs_source in ("langchain", "both"):
        docs_langchain = retriever.invoke(search_query)
        docs_langchain = filter_docs_by_score(docs_langchain, threshold=score_threshold)
        docs_langchain = mark_collection(docs_langchain, "langchain_docs")

    # Nomalize docs_scope: [] -> None (means "all uploads")
    allowed_files = docs_scope if docs_scope else None

    # Retrieve from user-uploaded docs (in-memory), if selected
    user_docs = []
    if docs_source in ("user", "both"):
        user_docs = retrieve_user_docs(
            session_id=session_id,
            query=search_query,
            k=k,
            allowed_files=allowed_files,
        )
        user_docs = mark_collection(user_docs, "user_uploads")

    # Merge both sets
    all_docs = list(docs_langchain) + list(user_docs)

    # Build the context string for the prompt
    context_str = format_docs_for_prompt(all_docs)

    # Style + mode instructions
    style_instructions = make_style_instructions(answer_style)
    mode_instructions = make_model_instructions(mode)

    # Run the chain with memory, passing the precomputed context
    result = with_history.invoke(
        {
            "question": query,
            "context": context_str,
            "style_instructions": style_instructions,
            "mode_instructions": mode_instructions,
        },
        config={"configurable": {"session_id": session_id}},
    )

    return {
        "answer": result.content,
        "source_documents": all_docs,
    }


def run_llm_stream(
    query: str,
    session_id: str,
    k: int = 5,
    use_mmr: bool = True,
    score_threshold: float = 0.55,
    answer_style: str = "Auto",
    use_rag: bool = True,
    mode: str = DEFAULT_MODE,
    docs_source: str = "both",
    docs_scope: Optional[List[str]] = None,
):
    if not use_rag:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)
        style_instructions = make_style_instructions(answer_style)
        mode_instructions = make_model_instructions(mode)

        no_rag_prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant for developers.

            Mode behavior:
            {mode_instructions}

            Answer the question clearly and accurately.
            Use the style instructions below to adapt your tone and level of detail.

            Answer style instructions:
            {style_instructions}

            Chat history:
            {chat_history}

            Question: {question}
            Answer:
            """
        )

        base_chain = (
            {
                "question": (lambda x: x["question"]),
                "chat_history": (lambda x: x.get("chat_history", [])),
                "style_instructions": (lambda x: x.get("style_instructions", "")),
                "mode_instructions": (lambda x: x.get("mode_instructions", "")),
            }
            | no_rag_prompt
            | llm
        )

        with_history = RunnableWithMessageHistory(
            base_chain,
            get_session_history,
            input_messages_key="question",
            history_messages_key="chat_history",
        )

        full_answer = ""

        for chunk in with_history.stream(
            {
                "question": query,
                "style_instructions": style_instructions,
                "mode_instructions": mode_instructions,
            },
            config={"configurable": {"session_id": session_id}},
        ):
            text = getattr(chunk, "content", "") or ""
            if not text:
                continue

            full_answer += text
            yield {"type": "chunk", "content": text}

        # end event with empty docs
        yield {
            "type": "end",
            "answer": full_answer,
            "source_documents": [],
        }
        return

    with_history, retriever, rephrase_chain = _setup_rag(
        k=k,
        use_mmr=use_mmr,
        score_threshold=score_threshold,
        answer_style=answer_style,
        mode=mode,
    )

    # Use rephrased query for retrieval query for retrieval, but original question for answer
    search_query = rephrase_chain.invoke({"question": query}).strip() or query

    # Retrieve from Langchain docs (Pinecone), if selected
    docs_langchain = []
    if docs_source in ("langchain", "both"):
        docs_langchain = retriever.invoke(search_query)
        docs_langchain = filter_docs_by_score(docs_langchain, threshold=score_threshold)
        docs_langchain = mark_collection(docs_langchain, "langchain_docs")

    # Normalize doc_scope
    allowed_files = docs_scope if docs_scope else None

    # Retrieve from user-uploaded docs (in-memory), if selected
    user_docs = []
    if docs_source in ("user", "both"):
        user_docs = retrieve_user_docs(
            session_id=session_id,
            query=search_query,
            k=k,
            allowed_files=allowed_files,
        )
        user_docs = mark_collection(user_docs, "user_uploads")

    # Merge both sets
    all_docs = list(docs_langchain) + list(user_docs)

    # Build context string
    context_str = format_docs_for_prompt(all_docs)

    # Style + mode instructions
    style_instructions = make_style_instructions(answer_style)
    mode_instructions = make_model_instructions(mode)

    full_answer = ""

    # Stream chunks from the LLM with memory
    for chunk in with_history.stream(
        {
            "question": query,
            "context": context_str,
            "style_instructions": style_instructions,
            "mode_instructions": mode_instructions,
        },
        config={"configurable": {"session_id": session_id}},
    ):
        # Chunk is an AIMessageChunk; grab its text content
        text = getattr(chunk, "content", "") or ""
        if not text:
            continue

        full_answer += text

        # Yield incremental token(s) / text
        yield {
            "type": "chunk",
            "content": text,
        }

    # Final event with full answer + all docs
    yield {
        "type": "end",
        "answer": full_answer,
        "source_documents": all_docs,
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