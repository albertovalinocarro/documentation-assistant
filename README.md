# LangChain Documentation Assistant

[![Tests](https://github.com/albertovalinocarro/documentation-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/albertovalinocarro/documentation-assistant/actions/workflows/tests.yml)

An AI-powered documentation assistant built on LangChain. Ask questions about LangChain docs, upload your own files, and get context-aware answers with inline citations, via a Streamlit chat interface or a CLI.

![Documentation Assistant UI](docs/screenshot.png)

---

## Features

- **Agent mode** — An LLM router picks the best strategy per question (LLM only, LangChain docs, your uploads, both, or "teach me this file")
- **Inline citations** — Clickable `[n]` references with hover previews, linked to a sources panel
- **Smarter retrieval** — MMR (maximal marginal relevance) search, similarity-score filtering, and an adjustable `k`
- **File-scoped Q&A** — Restrict answers to one or more specific uploaded files
- **Conversation memory** — Follow-up questions are rephrased into standalone queries using chat history
- **RAG-powered Q&A** — Retrieval-Augmented Generation over LangChain documentation and your own uploaded files
- **Multiple retrieval strategies** — LangChain docs only, user uploads only, or both combined
- **Streaming chat UI** — Interactive Streamlit interface with real-time streamed responses
- **Chat modes** — Docs Tutor, Code Assistant, and Debug Doctor personas
- **Answer styles** — Auto, Beginner, or Expert
- **Teaching mode** — Get a summary, key concepts, and flashcards for any uploaded file
- **Document ingestion pipeline** — Async batch ingestion from web URLs into Pinecone
- **CLI interface** — Ingest, query, and interact from the terminal
- **Multi-format uploads** — PDF, Excel, CSV, TXT, MD and Python files in the web UI; TXT, MD, PDF, DOCX, HTML and RST in the package

---

## Tech Stack

| Layer | Tools |
|---|---|
| LLM & Embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) |
| AI Framework | LangChain, LangChain Community |
| Vector Store | Pinecone / Chroma |
| Web UI | Streamlit |
| Web Crawling | Tavily, BeautifulSoup4 |
| Document Parsing | PyPDF2, python-docx, Unstructured |
| Observability | LangSmith (optional) |

---

## Origins and what I built

This project started from the starter code of Eden Marco's LangChain course ([emarco177/documentation-helper](https://github.com/emarco177/documentation-helper)), which provided a basic ingestion script and a minimal RAG chat. Since October 2025 I have rebuilt and extended it, including:

- The Streamlit UI: chat bubbles, sidebar controls, streaming responses, friendly error handling
- Retrieval improvements: MMR, score filtering, smart chunking with metadata enrichment, source-aware citations
- Uploads with ad-hoc indexing, a docs-source selector, and file-scoped Q&A
- Chat modes (Docs Tutor / Code Assistant / Debug Doctor) and answer styles (Beginner / Expert)
- "Teach me this file" (summary, key concepts, flashcards) and answer self-evaluation
- An LLM-based agent router that chooses a strategy per question
- A model-context inspector to visualise memory and retrieved chunks
- The `documentation_helper` package, CLI and test suite

The full history, including the original course commits, is kept in git.

---

## Prerequisites

- Python 3.11+
- An OpenAI API key
- (Optional) Pinecone account, Tavily API key, LangSmith API key

---

## Installation

The repo has two parts that can be used independently:

- **The Streamlit app** (`main.py` + `backend/`) — the main project, using OpenAI and Pinecone
- **The `documentation_helper` package** — a standalone library and CLI that uses a local Chroma vector store

`requirements.txt` installs what both need.

```bash
git clone https://github.com/albertovalinocarro/documentation-assistant.git
cd documentation-assistant
pip install -r requirements.txt
```

Or using Pipenv:

```bash
pipenv install
```

For development dependencies:

```bash
pip install -r requirements-dev.txt
```

---

## Configuration

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=sk-...

# Optional — vector store
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=...

# Optional — web crawling / ingestion
TAVILY_API_KEY=...
DOCS_URL=https://python.langchain.com/

# Optional — LangSmith tracing
LANGCHAIN_API_KEY=...
LANGCHAIN_TRACING_V2=true
```

You can also run the install script to generate a `.env` template automatically:

```bash
python install.py
```

---

## Usage

### Web UI (Streamlit)

```bash
streamlit run main.py
```

Open `http://localhost:8501` in your browser. Use the sidebar to choose a retrieval strategy, chat mode, and answer style. Upload files directly from the interface.

### CLI

```bash
# Interactive session
python -m documentation_helper.cli interactive

# Single query
python -m documentation_helper.cli query "How does LCEL work?"

# Search documents
python -m documentation_helper.cli search "chains"

# Ingest documents
python -m documentation_helper.cli ingest --source path/to/docs/
```

---

## Document Ingestion

To ingest LangChain documentation (or any web-based docs) into Pinecone:

```bash
python ingestion.py
```

Configure `DOCS_URL` in your `.env` to point to the documentation site you want to index. The ingestion pipeline crawls URLs asynchronously in batches, chunks the content, embeds it, and uploads to Pinecone.

---

## Project Structure

```
.
├── main.py                    # Streamlit web application
├── backend/
│   └── core.py                # LLM chains, retrieval logic, session memory
├── documentation_helper/      # Installable Python package
│   ├── cli.py                 # CLI commands
│   ├── config.py              # Configuration dataclasses
│   ├── core.py                # DocumentationHelper class
│   ├── ingestion.py           # Document ingestion
│   ├── retrieval.py           # Vector retriever abstraction
│   └── utils.py               # Shared utilities
├── ingestion.py               # Async batch ingestion script (Tavily crawl → Pinecone)
├── logger.py                  # Coloured console logging for ingestion
├── install.py                 # Setup helper that writes a .env template
├── examples/                  # Usage examples for the package
├── tests/                     # Test suite (pytest)
└── docs/                      # README assets
```

---

## Running Tests

```bash
pytest
pytest --cov=documentation_helper tests/
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.

---

## Author

Created by Alberto Valiño Carro, building on Eden Marco's LangChain course starter code (Apache 2.0).
