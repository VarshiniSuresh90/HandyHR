# Employee Handbook RAG CLI

A command-line retrieval-augmented generation (RAG) application that answers questions about a PDF employee handbook. It uses Ollama for local embeddings and chat, and ChromaDB for vector storage.

## Stack

- Python
- [Ollama](https://ollama.com/)
- `nomic-embed-text` for embeddings
- `qwen3:1.7b` for answer generation
- ChromaDB for local vector storage
- pypdf for PDF text extraction

## Prerequisites

1. Install Python and [Ollama](https://ollama.com/download).
2. Start the Ollama service.
3. Download the required models:

   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen3:1.7b
   ```

4. Put a PDF handbook at `documents/employee_handbook.pdf`. The application currently uses this fixed path.

Do not add an internal or confidential handbook to a public repository. Use a public, synthetic, or otherwise authorized sample document for demos.

## Setup

From the repository root, create and activate a virtual environment, then install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run

```powershell
python rag_app.py
```

Ask questions at the prompt. Enter `exit` to quit.

## How it works

1. Extracts text from the configured PDF.
2. Splits the text into 500-character chunks with 50-character overlap.
3. Embeds the chunks with `nomic-embed-text` and stores them in a local ChromaDB database under `chroma_db/`.
4. Embeds each question, retrieves up to three relevant chunks, and asks `qwen3:1.7b` to answer using that context.

The app recreates its ChromaDB collection and reprocesses the PDF each time it starts. The local database is therefore disposable and is not needed in Git.

## Current limitations

- The PDF path, model names, chunk size, and retrieval count are fixed in `rag_app.py`.
- Only text-based PDFs are supported; scanned documents need OCR.
- Answers do not include citations or page numbers.
- There are no automated tests yet.
- Ollama must be installed and running locally; model downloads require disk space.

## Project files

```text
.
├── documents/
│   └── employee_handbook.pdf   # Add your authorized PDF here; not tracked by Git
├── rag_app.py
├── requirements.txt
└── README.md
```

## License

No license has been added yet. Add a license before publishing if you want to specify how others may use, modify, and distribute this project.
