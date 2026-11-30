
import streamlit as st

st.set_page_config(
    page_title="Intelligent Document AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Intelligent Document AI - RAG")

st.write(
    "Upload your documents and ask questions "
    "to get answers based on their content."
)

st.info("Project is currently under development.")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")

    question = st.text_input(
        "Ask a question about your document"
    )

    if question:
        st.write("Your question:", question)
        st.warning(
            "Question answering functionality will be added next."
        )
