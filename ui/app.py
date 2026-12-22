
import sys
import uuid
from pathlib import Path

import streamlit as st


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw"
VECTOR_DIRECTORY = PROJECT_ROOT / "data" / "index" / "chroma"


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

from app.storage.chat_history import (
    initialize_database,
    save_chat,
    get_all_chats,
    get_chat,
    delete_chat
)

from app.ingestion.pdf_loader import load_all_pdfs
from app.ingestion.chunker import create_chunks

from app.retrieval.embedding import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_search import BM25Search
from app.retrieval.hybrid_search import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker

from app.generation.answer_generator import AnswerGenerator
from app.verification.answer_verifier import AnswerVerifier


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AskAWS",
    page_icon="☁️",
    layout="wide"
)


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

initialize_database()


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .stButton > button {
        background-color: #ff9900;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: bold;
        min-height: 42px;
    }

    .stButton > button:hover {
        background-color: #ec8700;
        color: white;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "active_chat_id" not in st.session_state:

    st.session_state.active_chat_id = None


# --------------------------------------------------
# INITIALIZE RAG PIPELINE
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def initialize_pipeline():

    print("Initializing AskAWS pipeline...")

    # Load AWS documents

    documents = load_all_pdfs(
        str(PDF_DIRECTORY)
    )

    # Create chunks

    chunks = create_chunks(
        documents,
        chunk_size=300,
        overlap=60
    )

    # Initialize embedding model

    embedding_model = EmbeddingModel()

    # Initialize ChromaDB

    vector_store = VectorStore(
        persist_directory=str(VECTOR_DIRECTORY)
    )

    # Initialize BM25

    bm25_search = BM25Search(chunks)

    # Initialize reranker

    reranker = Reranker()

    # Initialize answer generator

    generator = AnswerGenerator()

    # Initialize answer verifier

    verifier = AnswerVerifier()

    print("AskAWS pipeline initialized successfully!")

    return {

        "documents": documents,

        "chunks": chunks,

        "embedding_model": embedding_model,

        "vector_store": vector_store,

        "bm25_search": bm25_search,

        "reranker": reranker,

        "generator": generator,

        "verifier": verifier

    }


# --------------------------------------------------
# PROCESS QUESTION
# --------------------------------------------------

def process_question(question, pipeline):

    # Step 1: Generate query embedding

    query_embedding = (
        pipeline["embedding_model"].generate_query_embedding(
            question
        )
    )

    # Step 2: Semantic search

    semantic_results = pipeline["vector_store"].search(
        query_embedding,
        top_k=20
    )

    # Step 3: BM25 search

    bm25_results = pipeline["bm25_search"].search(
        question,
        top_k=20
    )

    # Step 4: Hybrid retrieval

    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        k=60,
        top_k=20
    )

    # Step 5: Reranking

    retrieved_docs = pipeline["reranker"].rerank(
        question,
        hybrid_results,
        top_k=5
    )

    # Step 6: Answer generation

    answer = pipeline["generator"].generate_answer(
        question=question,
        retrieved_chunks=retrieved_docs
    )

    # Step 7: Answer verification

    verification_result = pipeline["verifier"].verify(
        answer=answer,
        retrieved_chunks=retrieved_docs
    )

    return (
        answer,
        retrieved_docs,
        verification_result
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("☁️ AskAWS")

    st.caption("AWS Knowledge Assistant")

    st.divider()

    # NEW CHAT BUTTON

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):

        st.session_state.active_chat_id = None

        st.rerun()

    st.divider()

    # CHAT HISTORY

    st.subheader("Chat History")

    saved_chats = get_all_chats()

    if not saved_chats:

        st.caption(
            "No saved conversations yet."
        )

    else:

        for chat in saved_chats:

            chat_id = chat["id"]

            question_title = chat["question"]

            if len(question_title) > 30:

                question_title = (
                    question_title[:30] + "..."
                )

            is_active = (
                st.session_state.active_chat_id == chat_id
            )

            button_label = (
                f"● {question_title}"
                if is_active
                else question_title
            )

            col1, col2 = st.columns(
                [5, 1]
            )

            # OPEN CHAT

            with col1:

                if st.button(
                    button_label,
                    key=f"history_{chat_id}",
                    use_container_width=True
                ):

                    st.session_state.active_chat_id = chat_id

                    st.rerun()

            # DELETE CHAT

            with col2:

                if st.button(
                    "✕",
                    key=f"delete_{chat_id}"
                ):

                    delete_chat(chat_id)

                    if (
                        st.session_state.active_chat_id
                        == chat_id
                    ):

                        st.session_state.active_chat_id = None

                    st.rerun()

    st.divider()

    # PIPELINE FEATURES

    st.subheader("Pipeline Features")

    st.write("📚 AWS PDF Knowledge Base")

    st.write("🔎 Semantic Search")

    st.write("🔑 BM25 Keyword Search")

    st.write("🔀 Reciprocal Rank Fusion")

    st.write("🎯 Cross-Encoder Reranking")

    st.write("🤖 Groq Answer Generation")

    st.write("🛡️ Citation and Claim Verification")

    st.divider()

    st.caption(
        "Powered by Python, ChromaDB and Groq"
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

st.title("☁️ AskAWS")

st.caption(
    "AI-powered AWS troubleshooting assistant "
    "using Retrieval-Augmented Generation"
)

st.divider()


# --------------------------------------------------
# LOAD PIPELINE
# --------------------------------------------------

with st.spinner(
    "Initializing AskAWS components..."
):

    try:

        pipeline = initialize_pipeline()

    except Exception as error:

        st.error(
            "Unable to initialize the AskAWS pipeline."
        )

        st.exception(error)

        st.stop()


# --------------------------------------------------
# KNOWLEDGE BASE INFORMATION
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Documents / Pages Loaded",
        len(pipeline["documents"])
    )

with col2:

    st.metric(
        "Knowledge Chunks",
        len(pipeline["chunks"])
    )

st.divider()


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

st.subheader(
    "How can I help you today?"
)

with st.form(
    "question_form",
    clear_on_submit=True
):

    question = st.text_area(
        "Enter your AWS question",

        placeholder=(
            "Example: Why can't I connect to my EC2 instance "
            "using SSH?"
        ),

        height=120
    )

    generate_button = st.form_submit_button(
        "Generate Answer",
        use_container_width=True
    )


# --------------------------------------------------
# GENERATE AND SAVE CHAT
# --------------------------------------------------

if generate_button:

    if not question.strip():

        st.warning(
            "Please enter an AWS question."
        )

    else:

        try:

            with st.spinner(
                "Searching AWS documentation and generating your answer..."
            ):

                answer, retrieved_docs, verification_result = (
                    process_question(
                        question,
                        pipeline
                    )
                )

            # Create chat record

            chat_entry = {

                "id": str(uuid.uuid4()),

                "question": question.strip(),

                "answer": answer,

                "retrieved_docs": retrieved_docs,

                "verification_result": verification_result

            }

            # Save to SQLite

            save_chat(chat_entry)

            # Select newly created conversation

            st.session_state.active_chat_id = (
                chat_entry["id"]
            )

            # Refresh application

            st.rerun()

        except Exception as error:

            st.error(
                "An error occurred while processing your question."
            )

            st.exception(error)


# --------------------------------------------------
# LOAD ACTIVE CHAT FROM SQLITE
# --------------------------------------------------

active_chat = None

if st.session_state.active_chat_id:

    active_chat = get_chat(
        st.session_state.active_chat_id
    )


# --------------------------------------------------
# DISPLAY ACTIVE CHAT
# --------------------------------------------------

if active_chat is not None:

    st.divider()

    # QUESTION

    st.subheader(
        "Your Question"
    )

    st.write(
        active_chat["question"]
    )

    # GENERATED ANSWER

    st.subheader(
        "Generated AWS Answer"
    )

    st.markdown(
        active_chat["answer"]
    )

    st.divider()

    # RETRIEVED EVIDENCE

    st.subheader(
        "Retrieved Evidence"
    )

    retrieved_docs = active_chat["retrieved_docs"]

    for index, doc in enumerate(
        retrieved_docs,
        start=1
    ):

        with st.expander(
            f"Evidence {index}"
        ):

            st.write(
                "**Source:**",
                doc.get("source", "Unknown")
            )

            st.write(
                "**Page:**",
                doc.get("page", "Unknown")
            )

            st.write(
                "**Chunk ID:**",
                doc.get("chunk_id", "Unknown")
            )

            if "reranker_score" in doc:

                try:

                    score = float(
                        doc["reranker_score"]
                    )

                    st.write(
                        "**Reranker Score:**",
                        round(score, 4)
                    )

                except (ValueError, TypeError):

                    st.write(
                        "**Reranker Score:**",
                        doc["reranker_score"]
                    )

            st.write(
                "**Evidence Text:**"
            )

            st.write(
                doc.get(
                    "text",
                    "No text available."
                )
            )

    st.divider()

    # ANSWER VERIFICATION

    st.subheader(
        "Answer Verification"
    )

    verification_result = (
        active_chat["verification_result"]
    )

    if verification_result.get("valid", False):

        st.success(
            "Answer verification passed."
        )

    else:

        st.warning(
            "Answer verification returned warnings or failed. "
            "Review the detailed verification report."
        )

    st.json(
        verification_result
    )

    st.divider()

    # DOWNLOAD ANSWER

    st.download_button(
        label="Download Answer",

        data=active_chat["answer"],

        file_name="askaws_answer.md",

        mime="text/markdown"
    )


else:

    st.info(
        "Ask an AWS question to get started, "
        "or select a previous conversation from the sidebar."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AskAWS | AI-powered AWS troubleshooting assistant"
)
