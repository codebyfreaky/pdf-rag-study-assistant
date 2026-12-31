from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

client = OpenAI(api_key="YOUR_GROQ_API_KEY_HERE",
                base_url="https://api.groq.com/openai/v1")
em_model = SentenceTransformer('all-MiniLM-L6-v2')
docments = [
    "Machine Learning is a branch of Artificial Intelligence that allows computers to learn from data without being explicitly programmed.",
    "Deep Learning is a subset of Machine Learning that uses neural networks with many layers.",
    "Overfitting happens when a model learns the training data too well, including noise, and performs poorly on new data.",
    "Python is a popular programming language for AI and Data Science because it is simple and has many libraries.",
    "Gradient Descent is an optimization algorithm used to minimize the loss function by updating weights."
]
doc_em = em_model.encode(docments)
def retrive(qurey,top_k=3):
    q_em = em_model.encode([qurey])
    scores = cosine_similarity(doc_em,q_em)[0]
    top_inc = np.argsort(scores)[::-1][:top_k]
    result = []
    for idx in top_inc:
        result.append({
            "content":docments[idx],
            "score":float(scores[idx])
        })
    return result    
def ask_r(qution):
    re = retrive(qution,top_k=3)
        
    context = "".join(r["content"]for r in re)
        
    promt = f"""
        you are a helpful study asistent.
        answer the qution using only context given below.
        if not the answer in  context you say i dont know
        context :{context}
        question : {qution}
        """
    respones = client.chat.completions.create(
        model ="openai/gpt-oss-120b",
        messages=[
            {
                    "role":"system","content":"You are a helpful assistant that only answers from the given context."
            },
            {
                    "role":"user","content":promt
            }
        ]
    )
    return respones.choices[0].message.content,re
    
question = "what is overfitting"
answer,soures = ask_r(question)
print("QUESTION  : ",question)
print("ANSWER : ",answer) 
for s in soures:
    print(f"SCORE : {s[\"score\"]:.3f},{s[\"content\"]}")   
    
t_text = [
    "What is overfitting?",                      # Type A - should answer
    "How can we reduce overfitting?",            # Type B - maybe partial
    "What is blockchain technology?",            # Type C - should say I don't know
    "Who invented Python?",                      # Type C
    "What is deep learning?"
]        
for q in t_text :
    print("-"* 60)
    print("qution :",q)
    answer , soures = ask_r(q)
    print("answer :",answer)
    for s in soures:
        print(f"score : {s[\"score\"]:.3f} , {s[\"content\"]}")