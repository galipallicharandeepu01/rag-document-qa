"""
Document Q&A System with RAG & LangChain
A domain-agnostic RAG system for natural-language Q&A over documents.
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# ---------- Page Config ----------
st.set_page_config(
    page_title="Document Q&A with RAG",
    page_icon="📚",
    layout="wide",
)

# ---------- Constants ----------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
PERSIST_DIR = "./chroma_db"

# Custom prompt to minimize hallucinations and enforce source citation
QA_PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the provided context from documents.

Rules:
1. Answer the question using ONLY information from the context below.
2. If the context does not contain the answer, say: "I cannot find the answer in the provided documents."
3. Be concise and accurate. Do not make up facts.
4. When relevant, mention which part of the document the answer comes from.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "chat_history", "question"],
)


# ---------- Helper Functions ----------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Load sentence-transformer embeddings (cached)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_document(file_path: str, file_type: str):
    """Load a document based on its type."""
    if file_type == "pdf":
        loader = PyPDFLoader(file_path)
    elif file_type == "txt":
        loader = TextLoader(file_path, encoding="utf-8")
    elif file_type == "docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    return loader.load()


def process_documents(uploaded_files):
    """Load, chunk, embed, and store documents in ChromaDB."""
    all_docs = []

    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        file_type = suffix.lstrip(".")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            docs = load_document(tmp_path, file_type)
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
            all_docs.extend(docs)
        finally:
            os.unlink(tmp_path)

    if not all_docs:
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(all_docs)

    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectorstore, len(chunks)


def build_qa_chain(vectorstore, groq_api_key: str, model_name: str):
    """Build the conversational retrieval chain."""
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=0.1,
        max_tokens=1024,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        verbose=False,
    )
    return chain


# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Configuration")

    default_key = os.getenv("GROQ_API_KEY", "")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        help="Get a free key at https://console.groq.com",
    )

    model_name = st.selectbox(
        "LLM Model",
        ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
        index=0,
    )

    st.divider()
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or DOCX",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    process_btn = st.button("🔄 Process Documents", type="primary", use_container_width=True)

    if st.button("🗑️ Clear Session", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.divider()
    st.caption("Built with LangChain · ChromaDB · Sentence-Transformers · Groq")


# ---------- Main Area ----------
st.title("📚 Document Q&A System")
st.caption("Ask questions about your documents using RAG (Retrieval-Augmented Generation)")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0

if process_btn:
    if not uploaded_files:
        st.warning("Please upload at least one document.")
    elif not groq_api_key:
        st.warning("Please provide a Groq API key in the sidebar.")
    else:
        with st.spinner("Processing documents... (chunking + embedding)"):
            try:
                result = process_documents(uploaded_files)
                if result:
                    vectorstore, n_chunks = result
                    st.session_state.qa_chain = build_qa_chain(
                        vectorstore, groq_api_key, model_name
                    )
                    st.session_state.doc_count = n_chunks
                    st.session_state.messages = []
                    st.success(
                        f"✅ Processed {len(uploaded_files)} document(s) into {n_chunks} chunks. "
                        "You can start asking questions!"
                    )
                else:
                    st.error("No content could be extracted from the uploaded files.")
            except Exception as e:
                st.error(f"Error processing documents: {e}")

if st.session_state.qa_chain:
    st.info(f"💡 Ready to answer questions. Index contains **{st.session_state.doc_count}** chunks.")
else:
    st.info("👈 Upload documents and click **Process Documents** to begin.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Source {i}** — `{src['source']}`")
                    if "page" in src:
                        st.caption(f"Page: {src['page']}")
                    st.text(src["preview"])
                    st.divider()

question = st.chat_input("Ask a question about your documents...")
if question:
    if not st.session_state.qa_chain:
        st.warning("Please upload and process documents first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.qa_chain.invoke({"question": question})
                    answer = response["answer"]
                    source_docs = response.get("source_documents", [])

                    sources = []
                    for doc in source_docs:
                        src_info = {
                            "source": doc.metadata.get("source", "Unknown"),
                            "preview": doc.page_content[:300] + "..."
                            if len(doc.page_content) > 300
                            else doc.page_content,
                        }
                        if "page" in doc.metadata:
                            src_info["page"] = doc.metadata["page"] + 1
                        sources.append(src_info)

                    st.markdown(answer)
                    if sources:
                        with st.expander("📎 Sources"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Source {i}** — `{src['source']}`")
                                if "page" in src:
                                    st.caption(f"Page: {src['page']}")
                                st.text(src["preview"])
                                st.divider()

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as e:
                    err_msg = f"Error: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg}
                    )
