from typing import Set
from dotenv import load_dotenv
import streamlit as st
from backend.core import run_llm, store  # import store for memory clearing

load_dotenv()

st.set_page_config(page_title="Documentation Helper Bot", page_icon="🤖")
st.header("📘 Documentation Helper Bot")

# Initialize session state
if "user_prompt_history" not in st.session_state:
    st.session_state["user_prompt_history"] = []
    st.session_state["chat_answer_history"] = []
    st.session_state["chat_history"] = []
    st.session_state["session_id"] = "session_" + st.session_state.get("run_id", "default")

# --- 🧭 Sidebar controls ---
with st.sidebar:
    st.subheader("⚙️ Controls")

    # Show session info
    st.markdown(f"**Session ID:** `{st.session_state['session_id']}`")
    st.markdown(f"**Messages:** {len(st.session_state['chat_answer_history'])}")

    # Clear chat button
    if st.button("🧹 Clear Chat"):
        st.session_state["user_prompt_history"].clear()
        st.session_state["chat_answer_history"].clear()
        st.session_state["chat_history"].clear()
        st.session_state["user_input"] = ""
        store.clear()
        st.success("✅ Chat history cleared!")

    # Optional debug toggle
    show_debug = st.toggle("🔍 Show memory contents (dev only)", value=False)
    if show_debug:
        st.write(store)

st.divider()  # separates sidebar visually from main chat area

# --- 💬 Main chat area ---
prompt = st.text_input(
    "Ask me anything about your documentation...",
    key="user_input"
)

# Helper to format sources
def create_source_string(source_urls: Set[str]) -> str:
    if not source_urls:
        return "No sources found"
    return "\n".join(f"{i}. {src}" for i, src in enumerate(sorted(source_urls), 1))

# Handle prompt submission
if prompt:
    with st.spinner("Thinking..."):
        response = run_llm(
            query=prompt,
            session_id=st.session_state["session_id"]
        )

        # Extract sources
        sources = {
            doc.metadata.get("source", "(no source)")
            for doc in response["source_documents"]
        }
        formatted = f"{response['answer']}\n\n**Sources:**\n{create_source_string(sources)}"

        # Update UI state
        st.session_state["user_prompt_history"].append(prompt)
        st.session_state["chat_answer_history"].append(formatted)
        st.session_state["chat_history"].append(("human", prompt))
        st.session_state["chat_history"].append(("ai", response["answer"]))

# Display the conversation
if st.session_state["chat_answer_history"]:
    st.markdown("### 💬 Conversation History")
    for response, user_prompt in zip(
        st.session_state["chat_answer_history"],
        st.session_state["user_prompt_history"]
    ):
        with st.chat_message("user"):
            st.markdown(user_prompt)
        with st.chat_message("assistant"):
            st.markdown(response)
