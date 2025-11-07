from typing import Set
from dotenv import load_dotenv
import streamlit as st
from backend.core import run_llm


load_dotenv()

st.header("Documentation Helper Bot")
# Initialize session state variables
prompt = st.text_input("Prompt", placeholder="Enter your question here...")

# Initialize session state variables for the user prompt and chat answer history 
# The session state is a dictionary that stores the state of the application
if "user_prompt_history" not in st.session_state:
    st.session_state["user_prompt_history"] = []

if "chat_answer_history" not in st.session_state:
    st.session_state["chat_answer_history"] = []

# Helper function to create a string of sources
def create_source_string(source_urls: Set[str]) -> str:
    if not source_urls:
        return "No sources found"
    sources_string = ""
    for i, source in enumerate(sorted(source_urls), 1):
        sources_string += f"{i}. {source}\n"
    return sources_string

# Main logic to handle the prompt
if prompt:
    with st.spinner("Thinking..."): # Show a spinner while the model is thinking
        response = run_llm(query=prompt)  # now a dict
        sources = {
            doc.metadata.get("source", "(no source)")
            for doc in response["source_documents"]
        }
        formatted = f"{response['answer']}\n\n**Sources:**\n{create_source_string(sources)}"

        # Add the user prompt and chat answer to the history
        st.session_state["user_prompt_history"].append(prompt)
        st.session_state["chat_answer_history"].append(formatted)

if st.session_state["chat_answer_history"]:
    # Display the chat history. Iterate over the chat answer and user prompt history in parallel.
    for response, user_prompt in zip(
        # Zip the chat answer and user prompt history in parallel.
        st.session_state["chat_answer_history"],
        st.session_state["user_prompt_history"]
    ):
        # Display the user prompt in a chat message
        with st.chat_message("user"):
            st.markdown(user_prompt)
        # Display the chat answer in a chat message
        with st.chat_message("assistant"):
            st.markdown(response)