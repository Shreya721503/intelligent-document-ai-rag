
from io import BytesIO

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def extract_text_from_pdf(pdf_file):
    """Extract text from every page of a PDF."""
    reader = PdfReader(BytesIO(pdf_file))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def split_into_chunks(text, chunk_size=500, overlap=100):
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_vector_store(pages):
    """Convert document chunks into embeddings and store them."""
    model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="document_chunks"
    )

    documents = []
    ids = []
    metadatas = []

    for page in pages:
        chunks = split_into_chunks(page["text"])

        for index, chunk in enumerate(chunks):
            documents.append(chunk)
            ids.append(f"page_{page['page']}_chunk_{index}")
            metadatas.append({"page": page["page"]})

    if not documents:
        return collection, model

    embeddings = model.encode(documents).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection, model


def retrieve_relevant_chunks(question, collection, model):
    """Find document chunks related to the user's question."""
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )

    return results
