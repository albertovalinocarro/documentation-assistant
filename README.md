# LangChain Documentation Assistant

An AI-powered documentation assistant built on LangChain. Ask questions about LangChain docs, upload your own files, and get context-aware answers via a Streamlit chat interface or a CLI.

---

## Features

- **RAG-powered Q&A** — Retrieval-Augmented Generation over LangChain documentation and your own uploaded files
- **Multiple retrieval strategies** — LangChain docs only, user uploads only, or both combined
- **Streaming chat UI** — Interactive Streamlit interface with real-time streamed responses
- **Chat modes** — Docs Tutor, Code Assistant, and Debug Doctor personas
- **Answer styles** — Auto, Beginner, or Expert
- **Teaching mode** — Get a summary, key concepts, and flashcards for any uploaded file
- **Document ingestion pipeline** — Async batch ingestion from web URLs into Pinecone
- **CLI interface** — Ingest, query, and interact from the terminal
- **Multi-format support** — TXT, MD, PDF, DOCX, HTML, RST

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

## Prerequisites

- Python 3.11+
- An OpenAI API key
- (Optional) Pinecone account, Tavily API key, LangSmith API key

---

## Installation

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
├── ingestion.py               # Async batch ingestion script (Pinecone)
├── examples/                  # Usage examples
├── tests/                     # Test suite
└── JupyterNotebooks/          # Tavily demo tutorials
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

## Creataed By:

Alberto Valiño Carro
