from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')
docomints = [
    {
        "id" : 1,
        "topic":"python",
        "content" : "python is a programing language we can use it simple and we can learn easy and python is a most popolure language in the world"
        
    },
    {
        "id":2,
        "topic": "machine learning",
        "content":"Machine learning main computer ko deta dete hai ta  ke vah data se seekh kar aur pettern samjh kar pridiction kar sake"
        
    },
    {
        "id":3,
        "topic":"underfiting",
        "content":"model itna simple aur kamzzor hota ha ke sahi se data ko pehchan hi nahi pata"
    },
    {
        "id":4,
        "topic":"suppvised learning",
        "content":"suppervised learning main hum computer ko feature aur labels data dono data hain take vah pattern samajh sake"
    }
]
content = [doc["content"]for doc in docomints]
sentence = model.encode(content)
def sementic_search(qurey,top_k=3):
    qurey =model.encode([qurey])
    simi = cosine_similarity(qurey,sentence)[0]
    sort= np.argsort(simi)[::-1][:top_k]
    result = []
    for idx in sort:
        result.append({
            "topic":docomints[idx]["topic"],
            "content":docomints[idx]["content"],
            "scores":round(float(sort[idx]))
        })
        return result
    
print("WELCOM TO SEMENTIC SEARCH AAP ")  
print("IF YOU EXIT , RUN QUIT")

while True:
    qurey = input("ENTERN THE QUTION : ").strip()
    if qurey.lower() == "quit":
        break
    if  not qurey:
        print("kuch likho")  
        continue
    print( "search result")
    results = sementic_search(qurey,top_k=3)
    for i,r in enumerate(results,1):
        print(f"{i} TOPIC : {r[\"topic\"]}")
        print(f" SCORES : {r[\"scores\"]}")
        print(f"content : {r[\"content\"]}")