import os
import numpy as np
from pypdf import PdfReader
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# API key code mein nahi, environment variable mein rakhein:
#   Mac/Linux: export GROQ_API_KEY="your_key"
#   Windows:   setx GROQ_API_KEY "your_key"
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def pdf_loader(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text


def create_chunks(text, chunk_size=100, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    return chunks


def embed(chunks):
    return embed_model.encode(chunks)


def retrieve(query, embeddings, chunks, top_k=3):
    q_emb = embed_model.encode([query])
    scores = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [{"content": chunks[i], "score": float(scores[i])} for i in top_idx]


def generate_answer(query, results):
    context = "\n\n".join(r["content"] for r in results)
    prompt = f"""You are a helpful study assistant.
Answer using only the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You only answer from inside the context."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def main():
    pdf_path = "pdf/python.pdf"
    chunks = create_chunks(pdf_loader(pdf_path))
    print(f"CHUNKS: {len(chunks)}")
    embeddings = embed(chunks)
    print("Chatbot ready. Type 'exit' to quit.")

    while True:
        query = input("Enter your question: ").strip()
        if query.lower() == "exit":
            print("Bye!")
            break
        if not query:
            continue
        results = retrieve(query, embeddings, chunks, top_k=3)
        print(generate_answer(query, results))
        for n, r in enumerate(results, 1):
            print(f"\n{n}. (score: {r['score']:.3f}) {r['content'][:200]}...")


if __name__ == "__main__":
    main()
