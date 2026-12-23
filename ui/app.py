
import sys
import uuid
from pathlib import Path

import streamlit as st


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"
PROCESSED_DIRECTORY = PROJECT_ROOT / "data" / "processed"

BM25_PATH = PROCESSED_DIRECTORY / "bm25_index.pkl"


# ==================================================
# PROJECT IMPORTS
# ==================================================

from app.storage.chat_history import (
    initialize_database,
    save_chat,
    get_all_chats,
    get_chat,
    delete_chat
)

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_search import BM25Search
from app.retrieval.hybrid_search import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker

from app.generation.answer_generator import AnswerGenerator
from app.verification.answer_verifier import AnswerVerifier


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AskAWS | AWS Knowledge Assistant",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Hide Streamlit chrome & sidebar */

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
footer {
    display: none !important;
}

/* Main application */

.stApp {
    background-color: #ffffff;
    color: #111827;
}

.block-container {
    max-width: 1060px;
    padding-top: 0 !important;
    padding-left: 2rem;
    padding-right: 2rem;
    padding-bottom: 2.5rem;
}

/* Full-bleed top navigation bar */

.askaws-topbar {
    width: 100vw;
    position: relative;
    left: 50%;
    right: 50%;
    margin-left: -50vw;
    margin-right: -50vw;
    background-color: #163350;
    margin-bottom: 1.5rem;
}

.askaws-topbar-inner {
    max-width: 1060px;
    margin: 0 auto;
    padding: 16px 2rem;
    display: flex;
    align-items: baseline;
    gap: 14px;
}

.askaws-brand {
    color: #ffffff;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.2;
}

.askaws-subtitle {
    color: #cbd5e1;
    font-size: 14px;
    font-weight: 400;
}

/* Headings */

.askaws-heading {
    font-size: 26px;
    font-weight: 700;
    color: #111827;
    margin: 18px 0 14px 0;
    line-height: 1.25;
}

.askaws-subheading {
    font-size: 18px;
    font-weight: 700;
    color: #111827;
    margin: 24px 0 12px 0;
    line-height: 1.3;
}

.askaws-field-label {
    font-size: 14px;
    font-weight: 500;
    color: #1f2937;
    margin-bottom: 6px;
}

/* Buttons */

.stButton > button {
    background-color: #ffffff;
    color: #163350;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 500;
    min-height: 40px;
    padding: 8px 16px;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

.stButton > button:hover {
    background-color: #f3f6fa;
    border-color: #163350;
    color: #163350;
}

.stButton > button:focus:not(:active) {
    border-color: #163350;
    color: #163350;
    box-shadow: 0 0 0 1px #163350;
}

/* Primary / Submit buttons */

.stButton > button[kind="primary"],
.stFormSubmitButton > button {
    background-color: #163350;
    color: #ffffff;
    border: 1px solid #163350;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 500;
    min-height: 40px;
    padding: 8px 20px;
    transition: background-color 0.15s ease;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
    background-color: #10263c;
    border-color: #10263c;
    color: #ffffff;
}

/* Common question grid buttons */

.askaws-examples .stButton > button {
    min-height: 60px;
    padding: 10px 18px;
    line-height: 1.35;
    white-space: normal;
}

/* Form container & inputs */

[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 8px;
    padding: 20px;
}

.stTextArea textarea,
.stTextInput input {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 6px !important;
    color: #111827 !important;
    font-size: 14px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #163350 !important;
    box-shadow: 0 0 0 1px #163350 !important;
}

/* Conversation view */

.question-box {
    background-color: #f4f7fb;
    border-left: 4px solid #163350;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 18px;
    color: #111827;
    font-size: 15px;
}

.answer-box {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 20px 22px;
    margin-bottom: 18px;
    color: #111827;
}

/* History cards */

.history-question {
    font-size: 15px;
    font-weight: 600;
    color: #111827;
    padding-top: 6px;
}

/* Expanders & metrics */

[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    margin-bottom: 10px;
}

[data-testid="stMetric"] {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 12px;
}

/* Divider & footer */

.askaws-divider {
    border: none;
    border-top: 1px solid #e5e7eb;
    margin: 28px 0 14px 0;
}

.askaws-footer {
    text-align: left;
    color: #5a6577;
    font-size: 13px;
    padding-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None

if "current_page" not in st.session_state:
    st.session_state.current_page = "ask"

if "question_input" not in st.session_state:
    st.session_state.question_input = ""


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

initialize_database()


# ==================================================
# INITIALIZE RAG PIPELINE
# ==================================================

@st.cache_resource(show_spinner=False)
def initialize_pipeline():
    print("Initializing AskAWS pipeline...")

    # Load BM25 index and reuse its chunks
    print("Loading saved BM25 index...")
    bm25_search = BM25Search.load(str(BM25_PATH))

    chunks = bm25_search.chunks
    print("Chunks loaded:", len(chunks))

    # Load embedding model
    print("Loading embedding model...")
    embedding_model = EmbeddingModel()

    # Initialize vector database
    print("Initializing ChromaDB...")
    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    # Initialize reranker
    print("Loading reranker...")
    reranker = Reranker()

    # Initialize answer generator
    generator = AnswerGenerator()

    # Initialize answer verifier
    verifier = AnswerVerifier()

    # Calculate unique document pages
    unique_pages = {
        (chunk["source"], chunk["page"])
        for chunk in chunks
    }

    documents = list(unique_pages)

    print("AskAWS pipeline initialized successfully!")

    return {
        "chunks": chunks,
        "documents": documents,
        "embedding_model": embedding_model,
        "vector_store": vector_store,
        "bm25_search": bm25_search,
        "reranker": reranker,
        "generator": generator,
        "verifier": verifier
    }
# ==================================================
# PROCESS QUESTION
# ==================================================

def process_question(question, pipeline):

    query_embedding = (
        pipeline["embedding_model"].generate_query_embedding(
            question
        )
    )

    semantic_results = pipeline["vector_store"].search(
        query_embedding,
        top_k=20
    )

    bm25_results = pipeline["bm25_search"].search(
        question,
        top_k=20
    )

    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        k=60,
        top_k=20
    )

    retrieved_docs = pipeline["reranker"].rerank(
        question,
        hybrid_results,
        top_k=5
    )

    answer = pipeline["generator"].generate_answer(
        question=question,
        retrieved_chunks=retrieved_docs
    )

    verification_result = pipeline["verifier"].verify(
        answer=answer,
        retrieved_chunks=retrieved_docs
    )

    return answer, retrieved_docs, verification_result


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def format_verification_status(result):

    if result.get("valid", False):
        return "Verified", "success"

    return "Needs Review", "warning"


# ==================================================
# TOP HEADER BAR & NAVIGATION
# ==================================================

st.markdown("""
<div class="askaws-topbar">
    <div class="askaws-topbar-inner">
        <span class="askaws-brand">AskAWS</span>
        <span class="askaws-subtitle">AWS Knowledge Assistant</span>
    </div>
</div>
""", unsafe_allow_html=True)

nav_col1, nav_col2, _ = st.columns([1.45, 1.0, 7.55], gap="small")

with nav_col1:
    if st.button("Ask a question", use_container_width=True):
        st.session_state.current_page = "ask"
        st.session_state.active_chat_id = None
        st.rerun()

with nav_col2:
    if st.button("History", use_container_width=True):
        st.session_state.current_page = "history"
        st.rerun()


# ==================================================
# LOAD PIPELINE
# ==================================================

with st.spinner("Loading AskAWS knowledge engine..."):
    try:
        pipeline = initialize_pipeline()
    except Exception as error:
        st.error("Unable to initialize the AskAWS pipeline.")
        st.exception(error)
        st.stop()


# ==================================================
# HISTORY VIEW
# ==================================================

if st.session_state.current_page == "history":

    st.markdown(
        '<h1 class="askaws-heading">History</h1>',
        unsafe_allow_html=True
    )

    saved_chats = get_all_chats()

    if not saved_chats:
        st.info("No saved conversations yet. Ask a question to get started.")
    else:
        for chat in saved_chats:
            chat_id = chat["id"]

            with st.container(border=True):
                col_q, col_open, col_del = st.columns([7, 1.2, 1.2], gap="small")

                with col_q:
                    st.markdown(
                        f'<div class="history-question">{chat["question"]}</div>',
                        unsafe_allow_html=True
                    )

                with col_open:
                    if st.button("Open", key=f"open_{chat_id}", use_container_width=True):
                        st.session_state.active_chat_id = chat_id
                        st.session_state.current_page = "ask"
                        st.rerun()

                with col_del:
                    if st.button("Delete", key=f"delete_{chat_id}", use_container_width=True):
                        delete_chat(chat_id)
                        if st.session_state.active_chat_id == chat_id:
                            st.session_state.active_chat_id = None
                        st.rerun()


# ==================================================
# ASK / CONVERSATION VIEW
# ==================================================

else:

    active_chat = None

    if st.session_state.active_chat_id:
        active_chat = get_chat(st.session_state.active_chat_id)

    if active_chat is not None:

        st.markdown(
            '<h1 class="askaws-heading">Answer</h1>',
            unsafe_allow_html=True
        )

        st.markdown("#### Your Question")
        st.markdown(
            f'<div class="question-box">{active_chat["question"]}</div>',
            unsafe_allow_html=True
        )

        st.markdown("#### AI-generated Answer")
        st.markdown('<div class="answer-box">', unsafe_allow_html=True)
        st.markdown(active_chat["answer"])
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("#### Answer Verification")
        verification_result = active_chat["verification_result"]
        status, status_type = format_verification_status(verification_result)

        if status_type == "success":
            st.success(f"✓ {status}")
        else:
            st.warning(f"⚠ {status}. Please review the verification report.")

        with st.expander("View detailed verification report"):
            st.json(verification_result)

        st.markdown("#### Retrieved Evidence")
        retrieved_docs = active_chat["retrieved_docs"]

        if not retrieved_docs:
            st.info("No retrieved evidence is available.")
        else:
            for index, doc in enumerate(retrieved_docs, start=1):
                source = doc.get("source", "Unknown source")
                page = doc.get("page", "Unknown")
                chunk_id = doc.get("chunk_id", "Unknown")

                with st.expander(f"Evidence {index}  ·  {source}  ·  Page {page}"):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.caption("SOURCE DOCUMENT")
                        st.write(source)

                    with col2:
                        st.caption("PAGE NUMBER")
                        st.write(page)

                    st.caption("CHUNK ID")
                    st.code(str(chunk_id))

                    if "reranker_score" in doc:
                        try:
                            score = float(doc["reranker_score"])
                            st.metric("Reranker Score", round(score, 4))
                        except (ValueError, TypeError):
                            st.write("Reranker Score:", doc["reranker_score"])

                    st.markdown("**Evidence Text**")
                    st.write(doc.get("text", "No text available."))

        action_col1, action_col2, _ = st.columns([1.8, 1.8, 6.4], gap="small")

        with action_col1:
            st.download_button(
                label="⬇ Download Answer",
                data=active_chat["answer"],
                file_name="askaws_answer.md",
                mime="text/markdown",
                use_container_width=True
            )

        with action_col2:
            if st.button("Ask another question", use_container_width=True):
                st.session_state.active_chat_id = None
                st.rerun()

    else:

        st.markdown(
            '<h1 class="askaws-heading">How can we help?</h1>',
            unsafe_allow_html=True
        )

        with st.form("question_form", clear_on_submit=True):
            st.markdown(
                '<div class="askaws-field-label">Describe your AWS issue</div>',
                unsafe_allow_html=True
            )

            question = st.text_area(
                "Describe your AWS issue",
                key="question_input",
                placeholder="Example: My EC2 instance is running, but I cannot connect through SSH.",
                height=110,
                label_visibility="collapsed"
            )

            generate_button = st.form_submit_button(
                "Get answer",
                type="primary"
            )

        if generate_button:
            if not question.strip():
                st.warning("Please enter an AWS question.")
            else:
                try:
                    with st.spinner(
                        "Searching AWS documentation, ranking evidence and generating your answer..."
                    ):
                        answer, retrieved_docs, verification_result = process_question(
                            question.strip(),
                            pipeline
                        )

                    chat_entry = {
                        "id": str(uuid.uuid4()),
                        "question": question.strip(),
                        "answer": answer,
                        "retrieved_docs": retrieved_docs,
                        "verification_result": verification_result
                    }

                    save_chat(chat_entry)
                    st.session_state.active_chat_id = chat_entry["id"]
                    st.rerun()

                except Exception as error:
                    st.error("An error occurred while processing your question.")
                    st.exception(error)

        st.markdown(
            '<h2 class="askaws-subheading">Common questions</h2>',
            unsafe_allow_html=True
        )

        examples = [
            "Why can't I connect to my EC2 instance using SSH?",
            "What causes an EC2 instance status check failure?",
            "How can I improve the reliability of my AWS workload?",
            "What are the AWS security pillar best practices?"
        ]

        def set_example_question(example_question):
            st.session_state.question_input = example_question

        st.markdown('<div class="askaws-examples">', unsafe_allow_html=True)

        row1_col1, row1_col2 = st.columns(2, gap="small")
        with row1_col1:
            st.button(
                examples[0],
                key="example_0",
                use_container_width=True,
                on_click=set_example_question,
                args=(examples[0],)
            )
        with row1_col2:
            st.button(
                examples[1],
                key="example_1",
                use_container_width=True,
                on_click=set_example_question,
                args=(examples[1],)
            )

        row2_col1, row2_col2 = st.columns(2, gap="small")
        with row2_col1:
            st.button(
                examples[2],
                key="example_2",
                use_container_width=True,
                on_click=set_example_question,
                args=(examples[2],)
            )
        with row2_col2:
            st.button(
                examples[3],
                key="example_3",
                use_container_width=True,
                on_click=set_example_question,
                args=(examples[3],)
            )

        st.markdown('</div>', unsafe_allow_html=True)


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<hr class="askaws-divider" />
<div class="askaws-footer">
    AI-generated answers can be wrong. Check the sources before changing production systems.
</div>
""", unsafe_allow_html=True)
