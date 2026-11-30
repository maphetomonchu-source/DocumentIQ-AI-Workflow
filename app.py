import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="DocumentIQ — AI Document & Workflow Prototype",
    page_icon="📄",
    layout="wide",
)

st.title("DocumentIQ")
st.caption("RAG Document Q&A & Structured Action Workflow Prototype")

with st.sidebar:
    st.header("1. API Configuration")
    env_key = os.getenv("OPENAI_API_KEY", "")
    api_key = st.text_input(
        "OpenAI API Key",
        value=env_key,
        type="password",
    )

    st.header("2. Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

st.subheader("Workspace Status")
col1, col2 = st.columns(2)
col1.metric("Uploaded Files", len(uploaded_files) if uploaded_files else 0)
col2.metric("Vector Index Status", "Pending (Tuesday)")
