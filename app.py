
import streamlit as st

from rag_pipeline import (
    extract_text_from_pdf,
    create_vector_store,
    retrieve_relevant_chunks
)

st.set_page_config(
    page_title="Intelligent Document AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Intelligent Document AI - RAG")

st.write(
    "Upload a PDF and search for information "
    "from its content."
)

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process Document"):
        with st.spinner("Processing your document..."):

            pages = extract_text_from_pdf(
                uploaded_file.getvalue()
            )

            if not pages:
                st.error("No readable text found in this PDF.")
            else:
                collection, model = create_vector_store(pages)

                st.session_state.collection = collection
                st.session_state.model = model
                st.success("Document processed successfully!")

    if "collection" in st.session_state:
        st.subheader("Ask Questions")

        question = st.text_input(
            "Enter your question about the document"
        )

        if st.button("Search Document"):
            if question.strip():
                with st.spinner("Searching document..."):

                    results = retrieve_relevant_chunks(
                        question,
                        st.session_state.collection,
                        st.session_state.model
                    )

                st.subheader("Relevant Information")

                for index, chunk in enumerate(
                    results["documents"][0],
                    start=1
                ):
                    page = results["metadatas"][0][index - 1]["page"]

                    st.markdown(f"**Result {index} — Page {page}**")
                    st.write(chunk)
                    st.divider()
            else:
                st.warning("Please enter a question.")
