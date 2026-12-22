\# AskAWS – Intelligent AWS Troubleshooting Assistant



\## Overview



AskAWS is an AI-powered AWS troubleshooting assistant that uses Retrieval-Augmented Generation (RAG) to answer AWS-related questions using a curated collection of AWS technical documentation.



It retrieves relevant information, generates contextual answers using a Large Language Model, and verifies generated answers using citation and claim verification components.



\## Problem Statement



AWS documentation is extensive, making it difficult for developers and cloud engineers to quickly identify relevant troubleshooting information.



AskAWS aims to simplify this process by allowing users to ask natural-language questions and receive documentation-grounded answers with source references.



\## Key Features



\- PDF-based AWS documentation ingestion.

\- Text extraction and overlapping document chunking.

\- Semantic search using sentence-transformer embeddings.

\- BM25 keyword-based retrieval.

\- Hybrid retrieval using Reciprocal Rank Fusion.

\- Cross-encoder reranking.

\- LLM-based answer generation using Groq.

\- Citation verification and NLI-based claim verification.

\- Streamlit conversational interface.

\- Persistent chat history.



\## System Architecture



1\. \*\*Document Ingestion:\*\* Extracts text from AWS PDF documents.

2\. \*\*Chunking:\*\* Splits documents into manageable overlapping chunks.

3\. \*\*Embedding:\*\* Converts document chunks into vector representations.

4\. \*\*Indexing:\*\* Stores vectors in ChromaDB and builds a BM25 index.

5\. \*\*Hybrid Retrieval:\*\* Combines semantic and keyword search.

6\. \*\*Reranking:\*\* Reorders retrieved passages by relevance.

7\. \*\*Answer Generation:\*\* Uses retrieved evidence to generate responses.

8\. \*\*Verification:\*\* Checks citations and evaluates claim support.

9\. \*\*User Interface:\*\* Provides an interactive Streamlit application.



\## Technology Stack



\- Python

\- Streamlit

\- ChromaDB

\- Sentence Transformers

\- BM25

\- Hugging Face Transformers

\- PyTorch

\- Groq API

\- PyMuPDF

\- SQLite



\## Project Structure



```text

AskAWS/

├── app/

│   ├── generation/

│   ├── ingestion/

│   ├── retrieval/

│   ├── storage/

│   ├── verification/

│   └── main.py

├── data/

│   ├── raw/

│   ├── processed/

│   └── index/

├── eval/

│   ├── evaluation\_dataset.json

│   └── passage\_relevance\_dataset.json

├── scripts/

├── ui/

│   └── app.py

├── .env.example

├── .gitignore

├── requirements.txt

└── README.md

```



\## Installation



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd AskAWS

```



Create a virtual environment:



```bash

python -m venv venv

```



Activate it on Windows:



```powershell

venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Configure the environment variable:



```env

GROQ\_API\_KEY=your\_groq\_api\_key\_here

```



Place the required AWS PDF documents inside `data/raw/`.



\## Build the Knowledge Base



```bash

python scripts/build\_vector\_index.py

```



\## Run the Application



```bash

streamlit run ui/app.py

```



\## Evaluation



The project includes separate evaluation workflows for retrieval, passage relevance, answer generation, and claim verification.



The evaluation datasets and scripts are maintained in the `eval/` and `scripts/` directories.



Detailed evaluation reports are generated locally and are not included in the public repository.



\## Current Limitations



\- Answer verification requires further calibration to improve validation reliability.

\- The current knowledge base focuses on a selected collection of AWS documentation.

\- Initial deployment requires provisioning document indexes and model dependencies.



\## Future Improvements



\- Improve citation and claim verification reliability.

\- Expand the AWS documentation knowledge base.

\- Improve unsupported-question detection.

\- Optimize retrieval and generation latency.

\- Deploy the application to a cloud hosting platform.



\## Security



API credentials should be stored in environment variables and must never be committed to Git.



\## Project Status



Core RAG functionality, retrieval evaluation, answer generation, verification components, and the Streamlit interface have been implemented. Further validation and deployment preparation are ongoing.

