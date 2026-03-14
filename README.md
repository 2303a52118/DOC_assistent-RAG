# Multi-Document RAG System

A Retrieval-Augmented Generation (RAG) pipeline that answers questions grounded in your own documents — not general LLM knowledge.

## How It Works

```
User Question → Embed Query → Search ChromaDB → Retrieve Top-K Chunks → LLM Generates Answer
```

1. Documents (PDF, TXT, DOCX) are loaded and split into chunks
2. Each chunk is embedded using OpenAI Embeddings and stored in ChromaDB
3. At query time, the most relevant chunks are retrieved via semantic search
4. Retrieved context + question are passed to GPT-3.5-Turbo to generate a grounded answer

## Features

- Multi-format support: PDF, TXT, DOCX
- Persistent vector store (ChromaDB)
- Source attribution — every answer shows which document it came from
- Clean Streamlit chat UI
- Custom prompt to prevent hallucination outside document scope

## Setup

```bash
git clone https://github.com/yourusername/multi-doc-rag
cd multi-doc-rag
pip install -r requirements.txt
streamlit run app.py
```

Then:
1. Enter your OpenAI API key in the sidebar
2. Upload one or more documents
3. Click **Build Knowledge Base**
4. Ask questions in the chat

## Tech Stack

| Component | Tool |
|---|---|
| Orchestration | LangChain |
| Vector Store | ChromaDB |
| Embeddings | OpenAI text-embedding-ada-002 |
| LLM | GPT-3.5-Turbo |
| UI | Streamlit |
| Doc Parsing | PyPDF, docx2txt |

## Project Structure

```
├── app.py              # Streamlit UI
├── rag_pipeline.py     # Core RAG logic
├── requirements.txt
└── README.md
```
