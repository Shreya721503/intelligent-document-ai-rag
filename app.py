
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
    "Upload a PDF and search for information from its content."
)

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    if st.button("Process Document"):

        with st.spinner("Processing your document..."):

            pages = extract_text_from_pdf(
                uploaded_file.getvalue()
            )

            vector_store, model = create_vector_store(pages)

            st.session_state["collection"] = vector_store
            st.session_state["model"] = model

        st.success("Document processed successfully!")


if "collection" in st.session_state:

    st.subheader("Ask Questions")

    question = st.text_input(
        "Enter your question about the document:"
    )

    if st.button("Search"):

        if question.strip():

            results = retrieve_relevant_chunks(
                question,
                st.session_state["collection"],
                st.session_state["model"]
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]

            if documents:

                st.subheader("Relevant Passages")

                for index, document in enumerate(documents):

                    page_number = metadatas[index]["page"]

                    st.markdown(
                        f"**Result {index + 1} | Page {page_number}**"
                    )

                    st.write(document)
                    st.divider()

            else:
                st.warning("No relevant information found.")

        else:
            st.warning("Please enter a question.")
