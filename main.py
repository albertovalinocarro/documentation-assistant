from typing import Set
from dotenv import load_dotenv
from requests import session
import streamlit as st
import streamlit.components.v1 as components
import re
import html
from backend.core import (
    run_llm,
    run_llm_stream,
    run_agent,
    store,
    evaluate_answer_with_docs,
    register_user_texts,
    get_user_file_list,
    teach_me_file,
)


load_dotenv()

st.set_page_config(page_title="Assistant", page_icon="🤖")

# --- Global styles ---
st.markdown(
    """
    <style>
    .chat-row { display: flex; margin: 0.35rem 0; align-items: flex-end; }
    .left  { justify-content: flex-start; }
    .right { justify-content: flex-end; }

    .avatar {
        width: 34px; height: 34px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        margin: 0 0.5rem; flex: 0 0 34px; font-size: 18px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.08);
    }
    .avatar.user { background: linear-gradient(90deg, #4b6cb7, #182848); color: #fff; }
    .avatar.bot  { background: #e9ecf2; color: #101828; }

    .bubble {
        display: inline-block;
        padding: 0.8rem 1rem;
        border-radius: 1rem;
        max-width: 80%;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        animation: fadeIn 0.25s ease-in;
        line-height: 1.45;
        word-wrap: break-word;
        white-space: pre-wrap;
    }
    .bubble.user { background: linear-gradient(90deg, #4b6cb7, #182848); color: #fff; }
    .bubble.bot  { background: #f6f7fb; border: 1px solid #e9ecf2; color: #101828; }

    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

    /* Markdown niceties inside bubbles */
    .bubble p { margin: 0 0 0.5rem 0; }
    .bubble p:last-child { margin-bottom: 0; }
    .bubble code { background: rgba(16,24,40,0.08); padding: 0.1rem 0.3rem; border-radius: 0.3rem; }
    .bubble pre { background: #0f172a; color: #e2e8f0; padding: 0.75rem; border-radius: 0.6rem; overflow-x: auto; }
    .bubble a { color: #2563eb; text-decoration: underline; }

    .typing-indicator {
        font-size: 0.9rem;
        color: #6b7280;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        margin-top: 0.2rem;
        margin-left: 0.25rem;
        animation: fadeIn 0.3s ease-in;
    }

    .typing-indicator-dot {
        width: 6px;
        height: 6px;
        border-radius: 999px;
        background-color: #9ca3af;
        display: inline-block;
        animation: typingBlink 1.2s infinite ease-in-out;
    }

    .typing-indicator-dot:nth-child(2) {
        animation-delay: 0.15s;
    }

    .typing-indicator-dot:nth-child(3) {
        animation-delay: 0.3s;
    }

    @keyframes typingBlink {
        0%, 20% { opacity: 0.2; transform: translateY(0); }
        50%     { opacity: 1;   transform: translateY(-2px); }
        100%    { opacity: 0.2; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Init session state ---
if "user_prompt_history" not in st.session_state:
    st.session_state["user_prompt_history"] = []
    st.session_state["chat_answer_history"] = []
    st.session_state["chat_history"] = []
    st.session_state["session_id"] = "session_" + st.session_state.get("run_id", "default")

# --- 🧭 Sidebar controls ---
with st.sidebar:
    st.subheader("⚙️ Controls")

    #1) Show session info
    with st.expander(" Session info", expanded=True):
        st.markdown(f"**Session ID:** `{st.session_state['session_id']}`")
        st.markdown(f"**🦜 Messages:** {len(st.session_state['chat_answer_history'])}")

        st.divider()

        # Clear chat button styles
        st.markdown(
            """
            <style>
            /* 🎨 Themed Clear Chat Button (sidebar) */
            section[data-testid="stSidebar"] button[kind="secondary"]:first-of-type {
                background: transparent !important;
                color: #ef4444 !important; /* red tone */
                border: 2px solid #ef4444 !important;
                font-weight: 600 !important;
                border-radius: 0.5rem !important;
                transition: 0.2s;
            }
            section[data-testid="stSidebar"] button[kind="secondary"]:first-of-type:hover {
                background: #ef4444 !important;
                color: white !important;
                transform: translateY(-1px);
                box-shadow: 0 2px 6px rgba(239,68,68,0.25);
            }
            </style>
            """,
            unsafe_allow_html=True
        )

        # Clear Chat button
        if st.button("🧹 Clear Chat", help="Erase the entire chat history"):
            st.session_state["user_prompt_history"].clear()
            st.session_state["chat_answer_history"].clear()
            st.session_state["chat_history"].clear()
            st.session_state["user_input"] = ""
            store.clear()
            st.success("✅ Chat history cleared!")

    # Divider style
    st.markdown("""
        <style>
        hr {
            margin: 0.8rem 0 !important;
            border-top: 1px solid rgba(0,0,0,0.15);
        }
        </style>
    """, unsafe_allow_html=True)

    st.divider()

    # 2) Retrieval settings
    with st.expander(" 📚 Retrieval settings", expanded=False):

        k = st.slider(
            " Retrieved documents (k)",
            min_value=2,
            max_value=10,
            value=5
        )

        st.divider()

        # MMR
        use_mmr = st.toggle(
            "🎯 Use MMR Retrieval",
            value=True,
            key="use_mmr",
            help="Maximal Marginal Relevance, smarter and diverse retrieval.",
        )

        st.divider()

        score_threshold = st.slider(
            "⚖️ Score threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.55,
            step=0.01,
            key="score_threshold",
            help="Drop docuemnts with similarity socre below this value."
        )
        
        st.divider()

        use_rag = st.toggle(
            "🧠 Use retrieval (RAG)",
            value=True,
            key="use_rag",
            help="Turn off to answer using only the base model (no docs).",
        )
        
    st.divider()

    # 3) Response / streaming mode
    with st.expander(" 🚀 Response mode", expanded=False):
        # 🔁 Streaming mode toggle (stores in session_state["streaming_mode"])
        st.toggle(
            "⚡ Streaming mode",
            value=False,
            key="streaming_mode",
            help="When enabled, answers stream token by token."
        )

        st.divider()
        
        # 🧠 Agent mode toggle
        st.toggle(
            "🧠 Agent mode (experimental)",
            value=False,
            key="agent_mode",
            help=(
                "When enabled, the assistant chooses between LLM-only, RAG, "
                "and Teach-me-file strategies automatically."
            ),
        )

        st.divider()

        # Chat mode
        chat_mode = st.selectbox(
            "💡 Chat mode",
            options=["Docs Tutor", "Code Assistant", "Debug Doctor"],
            index=0,
            key="chat_mode",
            help=(
                "Docs Tutor: step-by-step explanations.\n"
                "Code Assistant: concise, code-focused answers.\n"
                "Debug Doctor: focus on reading stack traces and fixing errors."
            ),
        )

        st.divider()

        # Answer style/type
        answer_style = st.selectbox(
            "Answer style",
            options=["🧩 Auto", "🌱 Beginner", "🧠 Expert"],
            index=0,
            key="answer_style",
            help=(
                "Auto: normal behavior. "
                "Beginner: more step-by-step and explanatory. "
                "Expert: concise, assumes you're an experienced dev."
            ),
        )
    
    st.divider()

    # ---  My documents (upload) ---
    with st.expander("📂 My uploads", expanded=False):
        uploaded_files = st.file_uploader(
            "Upload your own documents",
            type=["txt", "md", "py", "pdf", "csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="user_docs_uploader",
            help="These files are only stored in memory for this session.",
        )

        if uploaded_files:
            st.markdown(
                "_Files are not persisted; they live only in memory for this session._"
            )

            # Prepare texts + metadata for registration
            texts_with_meta = []
            for f in uploaded_files:
                filename = f.name
                lower_name = filename.lower()
                text = ""

                # -- PDF -----
                if lower_name.endswith(".pdf"):
                        try:
                            from PyPDF2 import PdfReader
                            reader = PdfReader(f)
                            pages_text = []
                            for page in reader.pages:
                                page_text = page.extract_text() or ""
                                pages_text.append(page_text)
                            text = "\n\n".join(pages_text)
                        except ImportError:
                            st.warning(
                                "PyPDF2 is not installed, cannot read PDF files. "
                                "Run `pip install PyPDF2` and restart."
                            )
                        except Exception as e:
                            st.warning(f"Could not read PDF '{filename}': {e}")
                
                # -- Excel / CSV -----
                elif lower_name.endswith((".xlsx", ".xls", ".csv")):
                    try:
                        import pandas as pd

                        if lower_name.endswith(".csv"):
                            df = pd.read_csv(f)
                        else:
                            df = pd.read_excel(f)

                        # Turn the table into a text representation
                        text = df.to_csv(index=False)
                    except ImportError:
                        st.warning(
                            "pandas is not installed, cannot read Excel/CSV files. "
                            "Run `pip install pandas` and restart."
                        )
                    except Exception as e:
                        st.warning(f"Could not read spreadsheet '{filename}': {e}")
                            
                # --- Plain text / markdown / code -----
                else:
                    try:
                        raw_bytes = f.read()
                    except Exception:
                        raw_bytes = b""

                    try:
                        text = raw_bytes.decode("utf-8", errors="ignore")
                    except Exception:
                        text = str(raw_bytes)

                # Skip empty result
                if not text or not text.strip():
                    continue

                meta = {
                    "source": filename,
                    "uploaded_file_name": filename,
                    "collection": "user_uploads",
                }
                texts_with_meta.append((text, meta))
            
            if texts_with_meta and st.button(
                "Index uploaded files",
                key="index_user_docs_button",
                type="primary",
            ):
                count = register_user_texts(
                    session_id=st.session_state["session_id"],
                    texts_with_meta=texts_with_meta,
                )
                st.success(f"Indexed {count} document chunks from your uploads.")
            else:
                st.caption("No files selected yet.")

        st.divider()

        # File-scoped QA controls
        st.markdown("🔍 **File scope for questions**")

        available_files = get_user_file_list(st.session_state["session_id"])

        if not available_files:
            st.caption("No indexed uploads yet for this session.")
        else:
            scope_mode = st.radio(
                "Limit retrieval to specific files?",
                options=["All uploads", "Choose files"],
                key= "user_docs_scope_mode",
            )

            if scope_mode == "Choose files":
                st.multiselect(
                    "Use only these files when 'My uploads' or 'Both' is selected:",
                    options=available_files,
                    key="user_docs_scope",
                    help="If you select nothing here, all uploads will be used.",
                )
            else:
                # When 'All uploads' is selected, we conceptually ignore user_docs_scope
                st.caption("All indexed uploads are eligible.")

        st.divider()

         # Docs source selector
        docs_source_label = st.selectbox(
            "💾 Docs source",
            options=["LangChain docs", "My uploads", "Both"],
            index=2,
            key="docs_source_label",
            help=(
                "Choose where to retrieve context from:\n"
                "- LangChain docs: only official docs (Pinecone index)\n"
                "- My uploads: only your uploaded files\n"
                "- Both: combine both as context"
            ),
        )

    st.divider()

    # 4) Debug tools
    with st.expander("🛠️ Debug tools", expanded=False):
        # Optional debug toggle
        show_debug = st.toggle("🔍 Show memory contents (dev only)", value=False)
        if show_debug:
            st.write(store)

        st.divider()

        # Retrieval debug section
        show_retrieval_debug = st.toggle(
            "📊 Show retrieval debug",
            value=False,
            key="show_retrieval_debug",
        )

        if show_retrieval_debug and "last_retrieval" in st.session_state:
            lr = st.session_state["last_retrieval"]
            docs = lr.get("docs", []) or []

            st.markdown("### 📊 Retrieval debug")
            st.markdown(
                f"- **Mode:** `{'MMR' if lr.get('use_mmr') else 'similarity'}`\n"
                f"- **k:** `{lr.get('k')}`\n"
                f"- **Score threshold:** `{lr.get('score_threshold'):.2f}`\n"
                f"- **Returned docs:** `{len(docs)}`"
            )

            if docs:
                lines = []
                for i, doc in enumerate(docs, 1):
                    meta = getattr(doc, "metadata", {}) or {}
                    score = meta.get("score")
                    score_str = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
                    raw_source = (
                        meta.get("source")
                        or meta.get("path")
                        or meta.get("file_name")
                        or "Unknown source"
                    )
                    title = meta.get("title") or str(raw_source).split("/")[-1]

                    collection = meta.get("collection")
                    if collection == "user_uploads":
                        origin_label = "🗂️ My uploads"
                    elif collection == "langchain_docs":
                        origin_label = "📘 LangChain docs"
                    else:
                        origin_label = "📚 Other"

                    lines.append(f"{i}. `{title}` — score: `{score_str}`")

                st.markdown("\n".join(lines))
            else:
                st.markdown("_No documents captured for this answer._")

        st.divider()

        # 🧪 Answer quality evaluation
        if st.button("🧪 Evaluate last answer", key="eval_last_answer"):
            # 1️⃣ Make sure we actually have retrieval info
            lr = st.session_state.get("last_retrieval")
            if not lr:
                st.warning("No retrieval data available yet. Ask a question first.")
            elif not st.session_state.get("chat_answer_history"):
                st.warning("No assistant answers yet to evaluate.")
            else:
                docs = lr.get("docs", []) or []
                last_answer_full = st.session_state["chat_answer_history"][-1]

                # Strip the Sources section so the evaluator focuses on the main answer text
                answer_body = last_answer_full.split("**Sources:**")[0].strip()

                with st.spinner("Evaluating answer quality..."):
                    eval_text = evaluate_answer_with_docs(answer_body, docs)

                st.session_state["last_eval"] = eval_text

        # Show last evaluation if available (outside, so it persists even if debug toggle off)
        if "last_eval" in st.session_state:
            st.markdown("#### 🧪 Answer quality")
            st.markdown(st.session_state["last_eval"])


# --- Header + Streaming badge (reads updated streaming_mode) ---
col_title, col_badge = st.columns([6, 2])

with col_title:
    st.header("📘 Documentation Assistant")

with col_badge:
    streaming_on = st.session_state.get("streaming_mode", False)
    label = "⚡ Streaming ON" if streaming_on else "💤 Streaming OFF"
    bg = "#22c55e" if streaming_on else "#e5e7eb"
    fg = "#064e3b" if streaming_on else "#4b5563"

    st.markdown(
        f"""
        <div style="
            margin-top: 1.4rem;
            display: inline-flex;
            align-items: center;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            background: {bg};
            color: {fg};
            border: 1px solid rgba(15,23,42,0.08);
            box-shadow: 0 1px 3px rgba(15,23,42,0.08);
        ">
            {label}
        </div>
        """,
        unsafe_allow_html=True
    )

     # Mode chip: RAG vs LLM-only
    use_rag = st.session_state.get("use_rag", True)
    mode_label = "🧠 RAG mode" if use_rag else "🧪 LLM-only"
    mode_bg = "#dbeafe" if use_rag else "#fee2e2"
    mode_fg = "#1d4ed8" if use_rag else "#b91c1c"

    st.markdown(
        f"""
        <div style="
            margin-top: 0.4rem;
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: {mode_bg};
            color: {mode_fg};
            border: 1px solid rgba(15,23,42,0.06);
        ">
            {mode_label}
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

# ---  Model context inspector ---
with st.expander("🧠 Model context inspector", expanded=False):
        lr = st.session_state.get("last_retrieval")

        if not lr:
            st.markdown(
                "_No recent answer yet. Ask a question and I'll show you what I used as context here._"
            )
        else:
            # Settings snapshot
            st.markdown("#### ⚙️ Settings snapshot")

            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown(f"- **Use RAG:** `{lr.get('use_rag', True)}`")
                st.markdown(f"- **Answer style:** `{lr.get('answer_style', 'Auto')}`")
                st.markdown(f"- **Chat mode:** `{lr.get('mode', 'Docs Tutor')}`")

            with col_right:
                st.markdown(f"- **k (top docs):** `{lr.get('k')}`")
                st.markdown(f"- **MMR enabled:** `{lr.get('use_mmr')}`")
                st.markdown(f"- **Score threshold:** `{lr.get('score_threshold')}`")

            # Last question
            question = lr.get("question")
            if question:
                st.markdown("#### ❓ Last question")
                st.markdown(f"> {question}")

            # Recent chat snapshot
            st.markdown("#### 💬 Recent chat (last 5 messages)")
            history = st.session_state.get("chat_history", [])
            if not history:
                st.markdown("_No chat history yet._")
            else:
                for role, content in history[-5:]:
                    label = "👤 You" if role == "user" else "🤖 Assistant"
                    preview = content.strip()
                    if len(preview) > 160:
                        preview = preview[:160] + "..."
                    st.markdown(f"- **{label}:** {preview}")

            # Retrieved docs snapshot
            st.markdown("#### 📄 Retrieved docs")
            docs = lr.get("docs") or []
            if not docs:
                st.markdown("_No docuemnts were retrieved for the last answer._")
            else:
                for i, doc in enumerate(docs, 1):
                    meta = getattr(docs, "metadata", {}) or {}
                    score = meta.get("score")
                    score_str = (
                        f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
                    )
                    raw_source = (
                        meta.get("source")
                        or meta.get("path")
                        or meta.get("file_name")
                        or "Unknown source"
                    )
                    title = meta.get("title") or str(raw_source).split("/")[-1]

                    snippet = getattr(doc, "page_content", "") or ""
                    snippet = snippet.strip().replace("\n", " ")
                    if len(snippet) > 260:
                        snippet = snippet[:260] + "..."

                    st.markdown(
                    f"**[{i}] {title}**  \n"
                    f"Score: `{score_str}`  \n"
                    f"_Source_: `{raw_source}`"
                    )
                    st.markdown(f"> {snippet}")
                    st.markdown("---")

            # File-Scoped QA Mode
            docs_source = lr.get("docs_source", "both")
            docs_scope = lr.get("docs_scope") or []

            st.markdown(f"- 🔍 **Docs source:** `{docs_source}`")

            if docs_scope:
                scope_str = ", ".join(docs_scope)
                st.markdown(f"- 🔍 **Docs scope:** `{scope_str}`")
            else:
                st.markdown("- 🔍 **Docs scope:** `all uploads`")

st.divider()

# --- Teach me an uploaded file ---
with st.expander("🎓 Teach me an uploaded file", expanded=False):
    session_id = st.session_state.get("session_id")

    if not session_id:
        st.caption("Session not initialized yet.")
    else:
        files = get_user_file_list(session_id)

        if not files:
            st.caption("No indexed uploads yet for thi session.")
        else:
            selected_file = st.selectbox(
                "Choose a file to learn from",
                files,
                key="teach_me_file_choice",
            )

            teach_mode = st.radio(
                "What would you liek to generate?",
                options=["Summary", "Key concepts", "Flashcards"],
                key="teach_me_task",
                horizontal=True
            )

            # Derive backend task string
            task_map = {
                "Summary": "summary",
                "Key concepts": "concepts",
                "Flashcards": "flashcards",
            }
            task = task_map[teach_mode]

            # Read current chat mode & answer style from session_state
            chat_mode = st.session_state.get("chat_mode", "Docs Tutor")
            answer_style_label = st.session_state.get("answer_style", "🧩 Auto")
            style_map = {
                "🧩 Auto": "Auto",
                "🌱 Beginner": "Beginner",
                "🧠 Expert": "Expert",
            }
            answer_style = style_map.get(answer_style_label, "Auto")

            if st.button("Generate teaching output", key="teach_me_run", type="primary"):
                with st.spinner("Generating teaching output..."):
                    teaching_md = teach_me_file(
                        session_id=session_id,
                        filename=selected_file,
                        task=task,
                        answer_style=answer_style,
                        mode=chat_mode,
                    )
                st.markdown(teaching_md)

st.divider()

# --- 💬 Main chat area ---
with st.container():
    if st.session_state.get("clear_input", False):
        st.session_state["user_input"] = ""
        st.session_state["clear_input"] = False

    col1, col2 = st.columns([8, 1])

    with col1:
        prompt = st.text_area(
            "Ask me anything about your documentation...",
            key="user_input",
            height=80,
            placeholder="💬 Type your question here...",
            label_visibility="collapsed",
        )

    with col2:
        send_clicked = st.button("📨", key="send_button", help="Send message", type="primary")

# --- 🪄 JS shortcut: Enter → Send (Shift+Enter = newline) ---
components.html(
    """
    <script>
    const textareas = window.parent.document.querySelectorAll('textarea');
    for (const ta of textareas) {
        ta.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                const sendBtn = window.parent.document.querySelector('button[title="Send message"]');
                if (sendBtn) sendBtn.click();
            }
        });
    }
    </script>
    """,
    height=0,
)

# --- 🎨 Button styling ---
st.markdown(
    """
     <style>
    /* Align text area + button */
    div[data-testid="column"]:has(textarea) {
        display: flex;
        align-items: flex-end;
    }
    textarea {
        min-height: 70px !important;
        max-height: 200px !important;
        resize: none !important;
        overflow-y: auto !important;
        border-radius: 0.6rem !important;
        font-size: 1rem !important;
    }
    /* Bigger paper plane button */
    button[kind="primary"] {
        width: 100%;
        height: 70px !important;
        border-radius: 0.6rem;
        background: linear-gradient(90deg, #4b6cb7, #182848);
        color: white !important;
        border: none;
        font-size: 1.6rem;
        transition: 0.15s;
    }
    button[kind="primary"]:hover {
        transform: translateY(-1px);
        opacity: 0.9;
    }

    /* Fade-in animation for assistant messages */
    [data-testid="stChatMessage"][data-testid="stChatMessage"]:has(div[data-testid="stMarkdownContainer"]) {
        animation: fadeIn 0.6s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(5px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Helpers ---
def render_sources_markdown(docs) -> str:
    """
    Build a small markdown list of sources from the retrieved documents.

    Each line is numbered [i] so it matches the inline citations.
    """

    if not docs:
        return "No sources found"

    lines = []
    seen = set()

    for idx, doc in enumerate(docs, 1):
        meta = getattr(doc, "metadata", {}) or {}

        raw_source = (
            meta.get("source")
            or meta.get("path")
            or meta.get("file_name")
            or "Unknown source"
        )
        title = meta.get("title") or str(raw_source).split("/")[-1]

        # Determine origin
        collection = meta.get("collection")
        if collection == "user_uploads":
            origin_label = "🗂️ My uploads"
        elif collection == "langchain_docs":
            origin_label = "📘 LangChain docs"
        else:
            origin_label = "📚 Other"

        url = meta.get("url")
        if not url and isinstance(raw_source, str) and raw_source.startswith(("http://", "https://")):
            url = raw_source

        key = (title, url or raw_source, origin_label)
        if key in seen:
            continue
        seen.add(key)

        # Build markdown line
        if url:
            line = f"f[{idx}] [{title}]({url}) - _{origin_label}_"
        else:
            line = f"[{idx}] `{title}` — _{origin_label}_"
        
        lines.append(line)

    return "\n".join(lines) if lines else "No sources found"


def render_bubble(role: str, content_md: str):
    is_user = role in ("human", "user")
    align_class = "right" if is_user else "left"
    bubble_class = "user" if is_user else "bot"
    avatar_class = "user" if is_user else "bot"
    icon = "🧑‍💻" if is_user else "🤖"

    left, middle, right = st.columns([1, 10, 1])
    with middle:
        if is_user:
            st.markdown(
                f'''
                <div class="chat-row {align_class}">
                    <div class="bubble {bubble_class}">{content_md}</div>
                    <div class="avatar {avatar_class}">{icon}</div>
                </div>
                ''',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'''
                <div class="chat-row {align_class}">
                    <div class="avatar {avatar_class}">{icon}</div>
                    <div class="bubble {bubble_class}">{content_md}</div>
                </div>
                ''',
                unsafe_allow_html=True
            )

# Helper to build a citation map based on docs ordering (matches [1]..[N])
def build_citation_map(docs):
    """ 
    Build a map: citation_number -> {title, origin, snippet, anchor}
    The numbering matches your [1], [2], [3] context numbering.
    """
    citation_map = {}
    
    for idx, doc in enumerate(docs or [], 1):
        meta = getattr(doc, "metadata", {}) or {}
        
        raw_source = (
            meta.get("source")
            or meta.get("path")
            or meta.get("file_name")
            or "Unknown source"
        )
        title = meta.get("title") or str(raw_source).split("/")[-1]
        
        collection = meta.get("collection")
        if collection == "user_uploads":
            origin_label = "🗂️ My uploads"
        elif collection == "langchain_docs":
            origin_label = "📘 LangChain docs"
        else:
            origin_label = "📚 Other"
            
        snippet = (getattr(doc, "page_content", "") or "").strip().replace("\n", " ")
        if len(snippet) > 240:
            snippet = snippet[:240] + "..."
            
        citation_map[idx] = {
            "title": title,
            "origin": origin_label,
            "snippet": snippet,
            "anchor": f"source-{idx}",
        }
        
    return citation_map
               
# Helper to build a decorated answer where citations are clickable + hoverable
def decorate_answer_with_citations(answer: str, citation_map: dict) -> str:
    """
    Convert [1] citations into HTML anchors with tooltips:
      <a href="#src-1" title="...">[1]</a>

    Returns HTML string. Must be rendered with unsafe_allow_html=True.
    """
    if not answer or not citation_map:
        return html.escape(answer or "")
    
    # Escape the answer first to avoid HTML injection
    escaped = html.escape(answer)
    
    # Replace [n] with tooltip links
    pattern = re.compile(r"\[(\d+)\]")
    
    def repl(match):
        n = int(match.group(1))
        info = citation_map.get(n)
        if not info:
            return match.group(0)  # no change, leave as plain [n] if unknown
        
        tooltip = f"{info['origin']} — {info['title']} — {info['snippet']}"
        tooltip = html.escape(tooltip)
        
        # clickable link to anchor in sources
        return (
            f'<a href="#{info["anchor"]}" '
            f'title="{tooltip}" '
            f'style="text-decoration:none; font-weight:600;">'
            f'[{n}]</a>'
        )
        
    return pattern.sub(repl, escaped)

# Helper to build a sources panel with anchor targets
def render_sources_panel(docs, citation_map: dict):
    """
    Right-side sources panel with anchors.
    """
    if not docs:
        st.caption("No sources.")
        return
    
    for i, doc in enumerate(docs, 1):
        info = citation_map.get(i, {})
        anchor = info.get("anchor", f"src-{i}")
        title = info.get("title", f"Source {i}")
        origin = info.get("origin", "Unknown origin")
        snippet = info.get("snippet", "")
        
        # Anchor target
        st.markdown(f'<div id="{anchor}"></div>', unsafe_allow_html=True)
        
        with st.expander(f"📄 [{i}]: {title} - {origin}", expanded=False):
            st.markdown(f"**Snippet:** {snippet}")
            meta = getattr(doc, "metadata", {}) or {}
            score = meta.get("score")
            if isinstance(score, (int, float)):
                st.markdown(f"- **Similarity score:** `{score:.3f}`")
            source = meta.get("source") or meta.get("path") or meta.get("file_name")
            if source:
                st.markdown(f"- **Source:** `{source}`")
    

# --- Handle prompt submission ---
if send_clicked and prompt.strip():
    # Save user message in history
    st.session_state["user_prompt_history"].append(prompt)
    st.session_state["chat_history"].append(("human", prompt))

    bubble_placeholder = st.empty()
    scroll_placeholder = st.empty()  # used for auto-scroll JS

    # Read current modes from session_state
    use_streaming = st.session_state.get("streaming_mode", False)
    use_mmr = st.session_state.get("use_mmr", True)
    score_threshold = st.session_state.get("score_threshold", 0.55)
    use_rag = st.session_state.get("use_rag", True)
    agent_mode = st.session_state.get("agent_mode", False)

    # Read chat mode
    chat_mode = st.session_state.get("chat_mode", "Docs Tutor")

    # Docs source
    docs_source_label = st.session_state.get("docs_source_label", "Both")
    docs_source_map = {
        "LangChain docs": "langchain",
        "My uploads": "user",
        "Both": "both",
    }
    docs_source = docs_source_map.get(docs_source_label, "both")

    # File-scoped QA: derive docs_scope
    scope_mode = st.session_state.get("user_docs_scope_mode", "All uploads")
    
    if scope_mode == "Choose files":
        docs_scope = st.session_state.get("users_docs_scope", [])
    else:
        docs_scope = [] # empty list == "all uploads" on the backend
    
    # Use the correct key for answer style
    answer_style_label = st.session_state.get("answer_style_label", "🧩 Auto")
    style_map = {
        "🧩 Auto": "Auto",
        "🌱 Beginner": "Beginner",
        "🧠 Expert": "Expert",
    }
    answer_style = style_map.get(answer_style_label, "Auto")

    if agent_mode:
        # --- Agent mode: non-straming-only ---
        # Ensure history list exists
        st.session_state.setdefault("chat_history", [])

        # Append user message (if not already appended)
        st.session_state["chat_history"].append(("user", prompt))
    
        with st.chat_message("assistant"):
            with st.spinner("Agent is choosing a strategy and answering..."):
                agent_response = run_agent(
                    query=prompt,
                    session_id=st.session_state["session_id"],
                    k=k,
                    use_mmr=use_mmr,
                    score_threshold=score_threshold,
                    answer_style=answer_style,
                    mode=chat_mode,
                )
                
            answer = agent_response["answer"]
            docs = agent_response.get("source_documents", [])
            strategy = agent_response.get("strategy", "unknown")
            filename = agent_response.get("filename", "")
            
            # Show answer
            st.markdown(answer)
            
            # Optional: show a small note about what the agent chose
            info_line = f"🔎 Agent strategy: `{strategy}`"
            if filename:
                info_line += f", file: `{filename}`"
            st.caption(info_line)
            
            # Render sources below (reuse your existing render_sources_markdown)
            sources_md = render_sources_markdown(docs)
            with st.expander("📚 Sources", expanded=False):
                st.markdown(sources_md)
                
            # Persist assistant message for future reruns / history UI
            st.session_state["chat_history"].append(("assistant", answer))
                
            # Store retrieval info for inspector
            st.session_state["last_retrieval"] = {
                "question": prompt,
                "use_rag": strategy != "llm_only",
                "use_mmr": use_mmr,
                "score_threshold": score_threshold,
                "k": k,
                "answer_style": answer_style,
                "docs_source": "agent", # mark the agent decided
                "docs_scope": [], # agent-specific; optional to extend
                "strategy": strategy,
                "strategy_filename": filename,
                "docs": docs,
            }
           
    else:
        # --- Normal mode: use_streaming toggle + run_llm / run_llm_stream ---
        # STREAMING MODE
        if use_streaming:
            # Initial empty bubble (will be updated as text streams in)
            bubble_placeholder.markdown(
                """
                <div class="chat-row left">
                    <div class="avatar bot">🤖</div>
                    <div class="bubble bot"></div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Typing indicator under the input
            typing_placeholder = st.empty()
            typing_placeholder.markdown(
                """
                <div class="typing-indicator">
                    <span>🤖 Assistant is thinking</span>
                    <span class="typing-indicator-dot"></span>
                    <span class="typing-indicator-dot"></span>
                    <span class="typing-indicator-dot"></span>
                </div>
                """,
                unsafe_allow_html=True
            )

            full_answer = ""
            docs = []
            first_chunk = True

            try:
                # 🚿 Stream chunks and update the bubble progressively
                for event in run_llm_stream(
                    prompt,
                    st.session_state["session_id"],
                    k=k,
                    use_mmr=use_mmr,
                    score_threshold=score_threshold,
                    answer_style=answer_style,
                    use_rag=use_rag,
                    mode=chat_mode,
                    docs_source=docs_source,
                    docs_scope=docs_scope,
                ):
                    if event["type"] == "chunk":
                        full_answer += event["content"]
                        bubble_placeholder.markdown(full_answer) # plain while streaming
                    elif event["type"] == "end":
                        final_docs = event.get("source_documents", [])
                        
                # After stream ends: render decorated answer + sources panel
                citation_map = build_citation_map(final_docs)
                decorated_answer = decorate_answer_with_citations(full_answer, citation_map)
                
                col_answer, col_sources = st.columns([3, 2], gap="large")
                with col_answer:
                    bubble_placeholder.markdown(decorated_answer, unsafe_allow_html=True)
                with col_sources:
                    st.markdown("### 📚 Sources")
                    render_sources_panel(final_docs, citation_map)
                
                # ✅ Normal success path
                # After streaming finishes → append sources footer
                sources_md = render_sources_markdown(final_docs)
                full_answer_with_sources = (
                    full_answer + "\n\n**Sources:**\n" +sources_md
                )
                # Store in history
                st.session_state["chat_answer_history"].append(full_answer_with_sources)
                st.session_state["chat_history"].append(("ai", full_answer))

                # Store retrieval info for context inspector / debug panel
                st.session_state["last_retrieval"] = {
                    "question": prompt,
                    "use_rag": use_rag,
                    "use_mmr": use_mmr,
                    "score_threshold": score_threshold,
                    "k": k,
                    "answer_Style": answer_style,
                    "mode": chat_mode,
                    "docs": docs,
                }

            except Exception as e:
                # ❌ Error path: show friendly message instead of crashing
                typing_placeholder.empty()

                error_msg = (
                    "⚠️ Sorry, something went wrong while generating the answer. "
                    "Please try again in a moment."
                )

                bubble_placeholder.markdown(
                    f"""
                    <div class="chat-row left">
                        <div class="avatar bot">🤖</div>
                        <div class="bubble bot">{error_msg}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Add to history so user sees it in the conversation
                st.session_state["chat_answer_history"].append(error_msg)
                st.session_state["chat_history"].append(("ai", error_msg))

                # Optional: log to backend console for debugging
                print("Error in run_llm_stream:", repr(e))

        # NON-STREAMING MODE
        else:
            try:
                with st.spinner("Thinking..."):
                    response = run_llm(
                        query=prompt,
                        session_id=st.session_state["session_id"],
                        k=k,
                        use_mmr=use_mmr,
                        score_threshold=score_threshold,
                        answer_style=answer_style,
                        use_rag=use_rag,
                        mode=chat_mode,
                        docs_source=docs_source,
                        docs_scope=docs_scope,
                    )
                
                sources_md = render_sources_markdown(response["source_documents"])
                formatted = f"{response['answer']}\n\n**Sources:**\n{sources_md}"

                bubble_placeholder.markdown(
                    f"""
                    <div class="chat-row left">
                        <div class="avatar bot">🤖</div>
                        <div class="bubble bot">{formatted}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.session_state["chat_answer_history"].append(formatted)
                st.session_state["chat_history"].append(("ai", formatted))

                # Store retrieval info for debug panel
                st.session_state["last_retrieval"] ={
                    "question": prompt,
                    "use_rag": use_rag,
                    "use_mmr": use_mmr,
                    "score_threshold": score_threshold,
                    "k": k,
                    "mode": chat_mode,
                    "docs": docs,
                }

            except Exception as e:
                error_msg = (
                    "⚠️ Sorry, I couldn't reach the documentation backend. "
                    "Please try again in a moment."
                )

                bubble_placeholder.markdown(
                    f"""
                    <div class="chat-row left">
                        <div class="avatar bot">🤖</div>
                        <div class="bubble bot">{error_msg}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.session_state["chat_answer_history"].append(error_msg)
                st.session_state["chat_history"].append(("ai", error_msg))

                print("Error in run_llm:", repr(e))

    st.session_state["clear_input"] = True
    st.rerun()

# --- Display conversation ---
if st.session_state["chat_history"]:
    st.markdown("### 💬 Conversation History")
    for role, content in st.session_state["chat_history"]:
        render_bubble(role, content)
