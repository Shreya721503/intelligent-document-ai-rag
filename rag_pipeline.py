
from io import BytesIO
from collections import Counter
import re
import math

import numpy as np
from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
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


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def create_vector_store(pages):
    documents = []
    metadatas = []

    for page in pages:
        chunks = split_into_chunks(page["text"])

        for chunk in chunks:
            documents.append(chunk)
            metadatas.append({"page": page["page"]})

    vocabulary = sorted({
        word
        for document in documents
        for word in tokenize(document)
    })

    document_tokens = [tokenize(doc) for doc in documents]
    document_frequencies = Counter(
        word
        for tokens in document_tokens
        for word in set(tokens)
    )

    vectors = []

    for tokens in document_tokens:
        counts = Counter(tokens)
        vector = []

        for word in vocabulary:
            tf = counts[word] / max(len(tokens), 1)
            df = document_frequencies[word]
            idf = math.log((1 + len(documents)) / (1 + df)) + 1

            vector.append(tf * idf)

        vectors.append(vector)

    vector_store = {
        "documents": documents,
        "metadatas": metadatas,
        "vocabulary": vocabulary,
        "embeddings": np.array(vectors, dtype=float)
    }

    return vector_store, None


def retrieve_relevant_chunks(question, vector_store, model=None):
    documents = vector_store["documents"]
    metadatas = vector_store["metadatas"]
    vocabulary = vector_store["vocabulary"]

    if not documents or not vocabulary:
        return {
            "documents": [[]],
            "metadatas": [[]]
        }

    counts = Counter(tokenize(question))

    query_vector = np.array([
        counts[word] / max(sum(counts.values()), 1)
        for word in vocabulary
    ], dtype=float)

    embeddings = vector_store["embeddings"]

    denominator = (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(query_vector)
        + 1e-10
    )

    similarities = np.dot(embeddings, query_vector) / denominator

    top_indices = np.argsort(similarities)[::-1][:3]

    return {
        "documents": [[documents[i] for i in top_indices]],
        "metadatas": [[metadatas[i] for i in top_indices]]
    }
