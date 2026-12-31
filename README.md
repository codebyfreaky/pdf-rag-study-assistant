`pdf-rag-study-assistant` ke liye — file name: **`README.md`** — pura copy-paste:

```markdown
# PDF RAG Study Assistant

Ask questions about a PDF. The app retrieves the most relevant chunks with embeddings, then answers only from that context (says it doesn't know when the answer isn't there).

## Pipeline

1. Load PDF text (`pypdf`)
2. Chunk with overlap (default 100 words, 50 overlap)
3. Embed chunks with `SentenceTransformers` (`all-MiniLM-L6-v2`)
4. Retrieve top-k chunks by cosine similarity
5. Generate an answer with a Groq OpenAI-compatible chat model, grounded on retrieved context

## Stack

- Python 3.10+
- `pypdf`, `sentence-transformers`, `scikit-learn`, `numpy`
- `openai` SDK → Groq (`base_url=https://api.groq.com/openai/v1`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install pypdf openai sentence-transformers scikit-learn numpy
export GROQ_API_KEY="your_key_here"
```

Put a sample PDF at `pdf/python.pdf` (or change the path in `main()`).

**Never commit API keys.** Load the key from the environment:

```python
import os
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
```

## Run

```bash
python main.py
```

Type a question, or `exit` to quit. The CLI prints the answer and retrieval scores.

## Repo layout

```
pdf-rag-study-assistant/
  main.py
  mini_rag_eval.py
  semantic_search.py
  pdf/
    python.pdf
  README.md
  requirements.txt
  .gitignore
```

## Interview talking points

- RAG vs fine-tuning
- Chunking + overlap tradeoffs
- Dense retrieval (embeddings + cosine similarity)
- Grounding / “I don’t know” behavior

## Limits & next steps

- Try better chunking (page-aware / recursive)
- Add a small eval set (answerable vs out-of-scope)
- Optional Streamlit/Gradio UI for demos
```

Commit ke baad bolo **“main.py do”** — cleaned code (bina API key) bhej dunga.
