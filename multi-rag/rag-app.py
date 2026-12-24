
import os
import tempfile
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS


# -----------------------------------------
# 1. Load API Key
# -----------------------------------------

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    st.error("OpenAI API key is missing. Check your .env file.")
    st.stop()


# -----------------------------------------
# 2. Streamlit Page Configuration
# -----------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-PDF RAG Assistant")

st.write(
    "Upload multiple PDF documents and ask questions "
    "across all documents using AI."
)


# -----------------------------------------
# 3. Initialize Session State
# -----------------------------------------

if "store" not in st.session_state:
    st.session_state.store = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# -----------------------------------------
# 4. Upload Multiple PDF Files
# -----------------------------------------

st.subheader("Step 1: Upload PDF Documents")

files = st.file_uploader(
    "Select PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# -----------------------------------------
# 5. Process and Index PDFs
# -----------------------------------------

if st.button("Build Vector Database", type="primary"):

    if not files:
        st.warning("Please upload at least one PDF.")

    else:

        all_documents = []

        with st.spinner("Reading and processing PDF documents..."):

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    for uploaded_file in files:

                        pdf_path = os.path.join(
                            temp_dir,
                            uploaded_file.name
                        )

                        with open(pdf_path, "wb") as f:
                            f.write(uploaded_file.getvalue())

                        loader = PyPDFLoader(pdf_path)

                        documents = loader.load()

                        # Preserve original filename
                        for doc in documents:
                            doc.metadata["source"] = uploaded_file.name

                        all_documents.extend(documents)

                # Split all documents into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=150
                )

                chunks = text_splitter.split_documents(
                    all_documents
                )

                if not chunks:
                    st.error("No readable text found in uploaded PDFs.")
                    st.stop()

                # Generate embeddings
                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small"
                )

                # Create one FAISS vector database
                vector_store = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                # Save database in Streamlit session state
                st.session_state.store = vector_store
                st.session_state.chunk_count = len(chunks)
                st.session_state.indexed_files = [
                    f.name for f in files
                ]

                st.success(
                    f"Successfully indexed {len(chunks)} chunks!"
                )

                st.info(
                    f"Documents indexed: {len(files)}"
                )

            except Exception as e:
                st.error(f"PDF indexing failed: {str(e)}")


# -----------------------------------------
# 6. Display Indexing Information
# -----------------------------------------

if st.session_state.store is not None:

    st.divider()

    st.subheader("Indexing Summary")

    st.success(
        f"Total chunks indexed: {st.session_state.chunk_count}"
    )

    st.write("Uploaded documents:")

    for filename in st.session_state.indexed_files:
        st.write(f"📄 {filename}")


# -----------------------------------------
# 7. Ask Questions Across All PDFs
# -----------------------------------------

st.divider()

st.subheader("Step 2: Ask Questions")

question = st.text_input(
    "Enter your question:",
    placeholder="Ask something about your uploaded PDFs..."
)

if st.button("Get Answer"):

    if st.session_state.store is None:
        st.warning("Please upload and index PDFs first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching documents and generating answer..."):

            try:

                # Retrieve relevant chunks
                retriever = st.session_state.store.as_retriever(
                    search_kwargs={"k": 5}
                )

                relevant_docs = retriever.invoke(question)

                if not relevant_docs:
                    st.warning("No relevant information found.")
                    st.stop()

                # Prepare context with source information
                context_parts = []

                for doc in relevant_docs:

                    filename = doc.metadata.get(
                        "source", "Unknown document"
                    )

                    page = doc.metadata.get("page", 0) + 1

                    context_parts.append(
                        f"Source: {filename}, Page: {page}\n"
                        f"Content: {doc.page_content}"
                    )

                context = "\n\n".join(context_parts)

                # Initialize language model
                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0
                )

                prompt = f"""
You are a document-based AI assistant.

Answer the question using ONLY the supplied PDF context.

If the documents do not contain the answer,
clearly say that the information was not found.

If two or more documents disagree,
explicitly identify the conflicting information
and cite each relevant source.

Do not invent facts or sources.

QUESTION:
{question}

PDF CONTEXT:
{context}

Provide a clear and concise answer.
"""

                response = llm.invoke(prompt)

                # Display answer
                st.subheader("Answer")
                st.write(response.content)

                # Display sources
                st.subheader("Sources")

                seen_sources = set()

                for doc in relevant_docs:

                    filename = doc.metadata.get(
                        "source", "Unknown document"
                    )

                    page = doc.metadata.get("page", 0) + 1

                    source = (filename, page)

                    if source not in seen_sources:

                        st.caption(
                            f"📄 {filename} - Page {page}"
                        )

                        seen_sources.add(source)

            except Exception as e:
                st.error(f"Question answering failed: {str(e)}")


st.divider()

st.caption(
    "Built using Python, Streamlit, LangChain, OpenAI and FAISS."
)
