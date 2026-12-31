from pypdf import PdfReader
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

client = OpenAI(api_key="YOUR_GROQ_API_KEY_HERE",
                base_url="https://api.groq.com/openai/v1")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def pdf_loader(file_path):
    reader = PdfReader(file_path)
    full_t = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_t += text + "\n"
    return full_t

def creat_chunk(full_t,chunk_size=100,overlap=50):
    words = full_t.split()
    chunks = []
    for i in range(0,len(words),chunk_size-overlap):
        chunk =" ".join(words[i:i + chunk_size])  
        chunks.append(chunk)
        if i + chunk_size >= len(words)   : 
            break
    return chunks

def emm(chunks):
    return  embed_model.encode(chunks)  
def retrive(qurey ,emmbendings,chunks, top_k=3):
    em_q = embed_model.encode([qurey])
    scores = cosine_similarity(em_q,emmbendings)[0]
    top_in = np.argsort(scores)[::-1][:top_k] 
    result = []
    for idx in top_in:
        result.append({
            "content":chunks[idx],
            "score":float(scores[idx])
        })
    return result
def genrated_ask(qurey,retrive):
    context ="\n\n".join(r["content"]for r in retrive)
    promt = f"""
        you are a helpful study asistent.
        please give me answer inside the context.
        if answer is not in say i dont no below.
        information:
        {context}
        question:
        {qurey}
        
        """   
    respones =client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role":"system",
                "content":"you only answer from iside the context."
            },
            {
                "role":"user",
                "content":promt
            }
        ]
    )  
    
    return respones.choices[0].message.content
def main():
    pdf_path ="pdf/python.pdf"
    
    text = pdf_loader(pdf_path)
    chunks = creat_chunk(text)
    print(f"CHUNKS : {len(chunks)}")
    
    emmbending = emm(chunks)
    print("answaring chat bot ready")
    print("type exit for return")
    while True:
        qurey = input("enter the QUESTION : ")
        
        if qurey == "exit":
            print("bye bye")
            break
        if not qurey:
            continue
        retrived = retrive(qurey,emmbending,chunks,top_k=3)
        answer =genrated_ask(qurey,retrived)
        print(answer)
        for i,r in enumerate(retrived,1):
            print(f" {i} (SCORE: {r[\"score\"]:.3f} {r[\"content\"]})")
        
if __name__ == "__main__"   :
    main()             