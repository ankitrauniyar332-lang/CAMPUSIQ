import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
import pandas as pd

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from pypdf.errors import PdfReadError


load_dotenv(Path(__file__).resolve().with_name(".env"))

st.set_page_config(page_title="CampusIQ", page_icon="🎓")
st.title("🎓 CampusIQ - AI Knowledge Assistant")
st.caption("Ask questions from your college documents")


# Initialize language model
api_key = os.getenv("GROQ_API_KEY", "").strip()
model_name = os.getenv("GROQ_MODEL", "").strip()

if not api_key or not model_name:
    st.error("Configure GROQ_API_KEY and GROQ_MODEL in .env")
    st.stop()

llm = ChatGroq(
    model=model_name,
    api_key=api_key,
    temperature=0
)


def retrieve_documents(documents, question, limit=3):
    def tokenize(text):
        return re.findall(r"\w+", text.lower())

    query_terms = tokenize(question)
    if not query_terms:
        return []

    tokenized_docs = [tokenize(doc.page_content) for doc in documents]
    document_count = len(tokenized_docs)
    if not document_count:
        return []

    document_frequency = Counter(
        term
        for tokens in tokenized_docs
        for term in set(tokens)
    )
    average_length = sum(map(len, tokenized_docs)) / document_count or 1
    scores = []
    k1 = 1.5
    b = 0.75

    for doc, tokens in zip(documents, tokenized_docs):
        term_frequency = Counter(tokens)
        score = 0.0
        for term in query_terms:
            frequency = term_frequency[term]
            if not frequency:
                continue
            doc_frequency = document_frequency[term]
            inverse_frequency = math.log(
                1 + (document_count - doc_frequency + 0.5) / (doc_frequency + 0.5)
            )
            length_normalization = frequency + k1 * (
                1 - b + b * len(tokens) / average_length
            )
            score += inverse_frequency * frequency * (k1 + 1) / length_normalization
        if score > 0:
            scores.append((score, doc))

    scores.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scores[:limit]]


# Document processing
def load_document(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    content = uploaded_file.getvalue()
    if not content:
        raise ValueError("The uploaded file is empty.")

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as temp:
        temp.write(content)
        path = temp.name

    try:
        if suffix == ".pdf":
            docs = PyPDFLoader(path).load()

        elif suffix == ".txt":
            docs = TextLoader(path, encoding="utf-8").load()

        elif suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path)
            docs = [
                Document(
                    page_content=df.to_string(index=False),
                    metadata={"source": uploaded_file.name}
                )
            ]

        elif suffix in [".csv"]:
            df = pd.read_csv(path)
            docs = [
                Document(
                    page_content=df.to_string(index=False),
                    metadata={"source": uploaded_file.name}
                )
            ]

        else:
            raise ValueError("Unsupported file format")

        # Preserve source filename in metadata
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name

        return docs

    finally:
        os.remove(path)


# Upload interface
uploaded_files = st.file_uploader(
    "Upload PDF, TXT, CSV or Excel documents",
    type=["pdf", "txt", "csv", "xlsx", "xls"],
    accept_multiple_files=True
)

if st.button("Process Documents"):
    if not uploaded_files:
        st.warning("Please upload documents first.")

    else:
        st.session_state.pop("documents", None)
        all_docs = []

        with st.spinner("Reading documents..."):
            for file in uploaded_files:
                try:
                    all_docs.extend(load_document(file))
                except (
                    BadZipFile,
                    ImportError,
                    OSError,
                    UnicodeError,
                    ValueError,
                    PdfReadError,
                ) as exc:
                    st.error(f"Could not process '{file.name}': {exc}")
                    st.stop()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150
            )

            chunks = splitter.split_documents(all_docs)

            if not chunks:
                st.error(
                    "No readable text was found. Scanned PDFs need OCR before "
                    "they can be processed."
                )
                st.stop()

            st.session_state.documents = chunks

        st.success(
            f"Indexed {len(all_docs)} document pages/records "
            f"into {len(chunks)} searchable chunks."
        )


# Question and answer
st.divider()
st.subheader("Ask your documents")

question = st.text_input(
    "Enter your question"
)

if st.button("Get Answer"):

    if "documents" not in st.session_state:
        st.warning("Please process documents first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Searching knowledge base..."):

            results = retrieve_documents(st.session_state.documents, question)

            if not results:
                st.warning("No relevant documents found.")

            else:
                context = "\n\n".join(
                    [
                        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
                        f"Page: {doc.metadata.get('page', 'N/A')}\n"
                        f"Content: {doc.page_content}"
                        for doc in results
                    ]
                )

                prompt = f"""
You are CampusIQ, a college knowledge assistant.

Answer using only the supplied document context.
Do not invent facts.
If the context does not contain the answer,
say that sufficient information is not available.
Cite the source filename and page where possible.

CONTEXT:
{context}

QUESTION:
{question}
"""

                response = llm.invoke(prompt)

                st.markdown("### AI Answer")
                st.write(response.content)

                with st.expander("View retrieved source passages"):
                    for i, doc in enumerate(results, 1):

                        st.markdown(f"**Source passage {i}**")

                        st.caption(
                            f"File: {doc.metadata.get('source', 'Unknown')} | "
                            f"Page: {doc.metadata.get('page', 'N/A')}"
                        )

                        st.write(doc.page_content)
