import streamlit as st
import requests

API_URL = "https://rag-api-806278517927.europe-west1.run.app/ask"

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("💬 StackOverflow RAG Chatbot")

# Session memory (chat history)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# User input
query = st.chat_input("Ask your question...")

if query:
    # Show user message
    st.chat_message("user").write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # Call API
    with st.spinner("Thinking..."):
        try:
            response = requests.post(
                API_URL,
                json={"query": query}
            )

            data = response.json()

            if "answer" in data:
                answer = data["answer"]
            else:
                answer = f"Error: {data}"

        except Exception as e:
            answer = f"Request failed: {str(e)}"

    # Show assistant response
    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})