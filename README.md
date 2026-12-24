
# AskAWS – Intelligent AWS Troubleshooting Assistant

## Overview

AskAWS is an AI-powered AWS troubleshooting assistant built using Retrieval-Augmented Generation (RAG). It helps developers and cloud engineers find relevant information from a curated collection of AWS technical documentation through natural-language queries.

The system retrieves relevant documentation, generates contextual answers using a Large Language Model (LLM), and evaluates generated responses through citation verification and claim verification components.

## Problem Statement

AWS documentation is extensive, making it challenging for developers and cloud engineers to quickly identify relevant information when troubleshooting AWS-related issues.

AskAWS addresses this challenge by providing a conversational interface where users can ask questions in natural language and receive documentation-grounded answers with relevant source references.

## Key Features

- PDF-based AWS documentation ingestion.
- Text extraction and overlapping document chunking.
- Semantic search using Sentence Transformers.
- BM25 keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder-based reranking.
- LLM-based answer generation using Groq API.
- Citation verification.
- NLI-based claim verification.
- Interactive Streamlit conversational interface.
- Persistent chat history using SQLite.

## System Architecture

1. **Document Ingestion:** Extracts text from AWS PDF documentation using PyMuPDF.
2. **Text Chunking:** Splits extracted content into smaller, overlapping chunks.
3. **Embedding Generation:** Converts document chunks into vector representations using Sentence Transformers.
4. **Indexing:** Stores embeddings in ChromaDB and builds a BM25 keyword index.
5. **Hybrid Retrieval:** Combines semantic and keyword search using Reciprocal Rank Fusion.
6. **Reranking:** Uses a cross-encoder model to rank retrieved passages based on relevance.
7. **Answer Generation:** Uses an LLM through the Groq API to generate answers grounded in retrieved documentation.
8. **Answer Verification:** Performs citation validation and NLI-based claim verification.
9. **User Interface:** Provides an interactive conversational experience through Streamlit.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Vector Database | ChromaDB |
| Semantic Retrieval | Sentence Transformers |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| NLP and Verification | Hugging Face Transformers |
| Deep Learning | PyTorch |
| LLM Inference | Groq API |
| PDF Processing | PyMuPDF |
| Persistent Storage | SQLite |

## Project Structure

```text
AskAWS/
├── app/
│   ├── generation/
│   ├── ingestion/
│   ├── retrieval/
│   ├── storage/
│   ├── verification/
│   └── main.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── index/
│
├── eval/
│   ├── evaluation_dataset.json
│   └── passage_relevance_dataset.json
│
├── scripts/
│
├── ui/
│   └── app.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AskAWS
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows (PowerShell):**

```powershell
venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Make sure the `.env` file is included in `.gitignore` to prevent accidental exposure of credentials.

### 6. Add AWS Documentation

Place the required AWS PDF documentation files inside:

```text
data/raw/
```

## Build the Knowledge Base

After adding the AWS PDF documents, execute the indexing script:

```bash
python scripts/build_vector_index.py
```

This process prepares the document collection, generates embeddings, and builds the retrieval indexes required by the application.

## Run the Application

Start the Streamlit application using:

```bash
streamlit run ui/app.py
```

Once started, open the local URL displayed in the terminal to access the AskAWS conversational interface.

## Evaluation

AskAWS includes separate evaluation workflows for assessing different components of the RAG pipeline.

- **Retrieval Evaluation:** Measures the effectiveness of retrieving relevant documentation.
- **Passage Relevance Evaluation:** Evaluates the relevance of retrieved passages to user queries.
- **Answer Generation Evaluation:** Assesses the quality and relevance of generated responses.
- **Claim Verification Evaluation:** Evaluates whether generated claims are supported by retrieved evidence.

Evaluation datasets are maintained in the `eval/` directory, while the corresponding evaluation scripts are maintained in the `scripts/` directory.

Detailed evaluation reports are generated locally and are not included in the public repository.

## Current Limitations

- Citation and claim verification require further calibration to improve validation reliability.
- The current knowledge base covers only a selected collection of AWS documentation.
- Initial setup requires building document indexes and downloading the necessary model dependencies.
- Retrieval and generation latency can vary depending on model selection and available computational resources.

## Future Improvements

- Improve citation verification and claim validation reliability.
- Expand the knowledge base with additional AWS technical documentation.
- Improve unsupported-question detection and handling.
- Optimize retrieval and answer generation latency.
- Introduce more comprehensive evaluation metrics.
- Deploy the application to a cloud hosting platform.
- Improve scalability and support for larger documentation collections.

## Security

- Store API credentials in environment variables.
- Never commit `.env` files or API keys to GitHub.
- Use `.env.example` to document the required environment variables without exposing sensitive credentials.
- Ensure generated answers are evaluated against retrieved documentation to reduce unsupported responses.

## Project Status

Core functionality has been implemented, including:

- PDF document ingestion and processing.
- Semantic and keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Cross-encoder-based reranking.
- LLM-powered answer generation using Groq.
- Citation and claim verification components.
- Retrieval and answer evaluation workflows.
- Streamlit-based conversational interface.
- Persistent chat history using SQLite.

Further validation, verification calibration, and deployment preparation are ongoing.

---

## Author

Developed as an AI-powered AWS troubleshooting assistant using Retrieval-Augmented Generation (RAG).
