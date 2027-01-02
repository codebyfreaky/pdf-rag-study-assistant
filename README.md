# PDF RAG Study Assistant

A simple **Retrieval-Augmented Generation (RAG)** system that allows you to ask questions about a PDF document.

The system retrieves the most relevant text chunks using embeddings and then generates an answer strictly based on that context.

---

## How it works

1. Load PDF and extract text
2. Split text into chunks with overlap
3. Create embeddings using `SentenceTransformers`
4. Retrieve top relevant chunks using cosine similarity
5. Pass the retrieved context to an LLM to generate the final answer

---

## Tech Stack

- Python
- `pypdf`
- `sentence-transformers`
- `scikit-learn`
- `openai` (used with Groq API)

---

## Setup

```bash
pip install pypdf openai sentence-transformers scikit-learn numpy
```

Set your API key:

```bash
export GROQ_API_KEY="your_api_key_here"
```

---

## Run

```bash
python main.py
```

---

## Project Structure

```
pdf-rag-study-assistant/
├── main.py
├── pdf_chatboot.py
├── retrive.py
├── sementic_search_app.py
├── Ai_asissstent.py
└── README.md
```

---

## What I learned

- How RAG works end-to-end
- Importance of chunking and overlap
- Using embeddings for semantic search
- Grounding LLM responses to reduce hallucinations

---

## Future Improvements

- Better chunking strategy
- Add evaluation for retrieval quality
- Build a simple UI (Streamlit / Gradio)
- Support multiple documents
